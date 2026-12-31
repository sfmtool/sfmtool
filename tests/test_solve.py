# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

import shutil
from pathlib import Path

import numpy as np
import pytest
from types import SimpleNamespace

from click.testing import CliRunner

from sfmtool.cli import main

from .conftest import SEOUL_BULL_DIR


def _extracted_workspace(workspace_dir: Path, *init_options: str) -> Path:
    """The 17 seoul_bull images and their `camera_config.json` in
    `workspace_dir`, after `sfm ws init` with `init_options` and `sfm sift
    --extract`."""
    images = sorted(SEOUL_BULL_DIR.glob("seoul_bull_sculpture_*.jpg"))
    assert len(images) == 17
    for path in [*images, SEOUL_BULL_DIR / "camera_config.json"]:
        shutil.copy(path, workspace_dir / path.name)

    # Initialize workspace
    result = CliRunner().invoke(main, ["ws", "init", *init_options, str(workspace_dir)])
    assert result.exit_code == 0, result.output

    # Extract SIFT features
    result = CliRunner().invoke(main, ["sift", "--extract", str(workspace_dir)])
    assert result.exit_code == 0, result.output
    return workspace_dir


@pytest.fixture(scope="module")
def sift_workspace_once(tmp_path_factory) -> Path:
    """A workspace of the 17 images with their SIFT extracted. Read it; do not
    modify it.

    The images have 1954 to 2349 features each at the default cap of 8192. A cap
    of 1500 makes the solves from exhaustive matches faster and no less stable:
    in repeated runs the incremental mapper always registered 7 of the 17
    images (8 at the default cap), the global one all 17, and `--range 1-8` 7
    or 8 of its 8. A cap of 500 is too low: the incremental mapper registers only
    2 of the 17 images from the exhaustive matches.
    """
    return _extracted_workspace(
        tmp_path_factory.mktemp("sift_workspace"), "--max-features", "1500"
    )


@pytest.fixture
def sift_workspace(sift_workspace_once: Path, tmp_path: Path) -> Path:
    """Per-test copy of `sift_workspace_once`."""
    return Path(shutil.copytree(sift_workspace_once, tmp_path / "workspace"))


@pytest.fixture(scope="module")
def exhaustive_matches_once(sift_workspace_once: Path, tmp_path_factory) -> Path:
    """The `match --exhaustive` file of the 17 images, at the root of a copy of
    `sift_workspace_once`. Read it; do not modify it."""
    workspace_dir = tmp_path_factory.mktemp("exhaustive_matches")
    shutil.copytree(sift_workspace_once, workspace_dir, dirs_exist_ok=True)
    matches_path = workspace_dir / "test.matches"
    result = CliRunner().invoke(
        main,
        [
            "match",
            "--exhaustive",
            "--output",
            str(matches_path),
            str(workspace_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert matches_path.exists()
    return matches_path


@pytest.fixture
def exhaustive_matches(exhaustive_matches_once: Path, tmp_path: Path) -> Path:
    """Per-test copy of `exhaustive_matches_once` with its whole workspace. A
    `.matches` file finds its workspace first by the relative path it records,
    so the copy reads the copied workspace."""
    shutil.copytree(exhaustive_matches_once.parent, tmp_path / "workspace")
    return tmp_path / "workspace" / exhaustive_matches_once.name


@pytest.fixture(scope="module")
def cluster_matches_once(tmp_path_factory) -> Path:
    """The dataset-script front half: workspace, SIFT, cluster match. The
    clusters file is in its workspace's `matches/`. Read it; do not modify it.

    The features keep the default cap: at 1500 the mapper splits the scene into
    two models on some runs, and at the default it did not on any.
    """
    # The committed camera_config.json stays in place; the cluster recipe
    # passes no --camera-model.
    workspace_dir = _extracted_workspace(
        tmp_path_factory.mktemp("cluster_matches"), "--feature-tool", "sfmtool"
    )

    clusters_path = workspace_dir / "matches" / "seoul_bull-clusters.matches"
    result = CliRunner().invoke(
        main,
        [
            "match",
            "--cluster",
            "--cluster-d",
            "28",
            "--output",
            str(clusters_path),
            str(workspace_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert clusters_path.exists()
    return clusters_path


@pytest.fixture
def cluster_matches_workspace(
    cluster_matches_once: Path, tmp_path: Path
) -> tuple[Path, Path]:
    """Per-test copy of `cluster_matches_once`'s workspace, and the clusters
    file in it."""
    source_dir = cluster_matches_once.parent.parent
    workspace_dir = Path(shutil.copytree(source_dir, tmp_path / "workspace"))
    return workspace_dir, workspace_dir / cluster_matches_once.relative_to(source_dir)


def test_solve_no_mode(isolated_seoul_bull_image: Path):
    """Test that solve without -i or -g raises an error."""
    result = CliRunner().invoke(main, ["solve", str(isolated_seoul_bull_image)])
    assert result.exit_code != 0
    assert "Must specify either --incremental" in result.output


def test_solve_both_modes(isolated_seoul_bull_image: Path):
    """Test that specifying both modes raises an error."""
    result = CliRunner().invoke(
        main, ["solve", "-i", "-g", str(isolated_seoul_bull_image)]
    )
    assert result.exit_code != 0
    assert "Cannot specify both" in result.output


def test_solve_help_names_global_mapper():
    """`-g`'s help says the global solve is COLMAP's global mapper."""
    result = CliRunner().invoke(main, ["solve", "--help"])
    assert result.exit_code == 0, result.output
    help_text = " ".join(result.output.split())
    assert "Run global structure from motion with COLMAP's global mapper." in help_text
    assert "GLOMAP" not in help_text


def test_solve_refuses_flow_options_without_flow_match(tmp_path: Path):
    """--flow-preset and --flow-skip only apply to --flow-match."""
    for extra, expected in [
        (["--flow-preset", "fast"], "--flow-preset only applies to --flow-match."),
        (["--flow-skip", "3"], "--flow-skip only applies to --flow-match."),
        (
            ["--flow-preset", "fast", "--flow-skip", "3"],
            "--flow-preset, --flow-skip only apply to --flow-match.",
        ),
        # Giving the default value explicitly is refused as well.
        (["--flow-skip", "5"], "--flow-skip only applies to --flow-match."),
    ]:
        result = CliRunner().invoke(main, ["solve", "-i", str(tmp_path), *extra])
        assert result.exit_code == 2, result.output
        assert expected in " ".join(result.output.split())


def test_solve_refuses_flow_match_with_seq_overlap(tmp_path: Path):
    """Each --seq-overlap window matches exhaustively, so --flow-match is refused."""
    result = CliRunner().invoke(
        main,
        ["solve", "-i", str(tmp_path), "--seq-overlap", "10,2", "--flow-match"],
    )
    assert result.exit_code == 2, result.output
    assert "--flow-match cannot be used with --seq-overlap." in result.output


def test_solve_refuses_flow_match_with_matches_file(tmp_path: Path):
    """A .matches file already holds its matches, so --flow-match is refused."""
    matches_path = tmp_path / "pairs.matches"
    matches_path.touch()
    result = CliRunner().invoke(
        main, ["solve", "-i", str(matches_path), "--flow-match"]
    )
    assert result.exit_code == 2, result.output
    assert "--flow-match cannot be used with a .matches file." in result.output


def test_solve_no_paths():
    """Test that solve without paths raises an error."""
    result = CliRunner().invoke(main, ["solve", "-i"])
    assert result.exit_code != 0
    assert "Must provide image paths" in result.output


def test_solve_hands_over_an_image_the_paths_name_twice_once(
    tmp_path: Path, monkeypatch
):
    """An image named by its directory and by its own path is handed to the
    solve once: a COLMAP database refuses a repeated image name. The solve is
    replaced by a function that records its images."""
    (tmp_path / ".sfm-workspace.json").write_text('{"version": 2}')
    images = [tmp_path / f"a_{i}.jpg" for i in (1, 2, 3)]
    for path in images:
        path.touch()
    solved = []
    monkeypatch.setattr(
        "sfmtool._solve_driver._run_sfm",
        lambda paths, *args, **kwargs: solved.append(paths),
    )
    result = CliRunner().invoke(main, ["solve", "-i", str(images[2]), str(tmp_path)])
    assert result.exit_code == 0, result.output
    [paths] = solved
    assert paths[0] == images[2]
    assert sorted(paths) == images


def test_solve_incremental(sift_workspace: Path):
    """Test incremental SfM on a small set of images.

    It solves images 1-8, of which the mapper registers at least 6. From all
    17 it registers 7, but with small changes of the pixels it can stop at 2."""
    # Run incremental SfM
    output_path = sift_workspace / "test_solve.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "solve",
            "-i",
            "--range",
            "1-8",
            "--output",
            str(output_path),
            str(sift_workspace),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Running incremental SfM" in result.output
    assert "Found reconstruction" in result.output
    assert output_path.exists()

    # Verify the .sfmr file can be loaded
    from sfmtool.reconstruction import SfmrReconstruction

    recon = SfmrReconstruction.load(output_path)
    assert recon.image_count >= 3
    assert recon.point_count > 0
    assert recon.camera_count > 0

    # Each image's readings are the ones its .sift records, under the
    # conversion the .sift files record: the tensor bit for bit, the sharpness
    # rounded to the float16 the file stores.
    from sfmtool.fileio import SiftFile
    from sfmtool.sift.file import get_sift_path_from_recon

    for i, name in enumerate(recon.image_names):
        with SiftFile(get_sift_path_from_recon(recon, name)) as reader:
            assert (
                reader.feature_tool_metadata["feature_options"]["image_to_gray"]
                == recon.image_to_gray
            )
            assert recon.sharpness[i] == np.float32(
                np.float16(np.float32(reader.metadata["sharpness"]))
            )
            np.testing.assert_array_equal(
                recon.gradient_structure_tensors_xx_yy_xy[i],
                np.asarray(
                    reader.metadata["gradient_structure_tensor_xx_yy_xy"],
                    dtype=np.float32,
                ),
            )


def test_solve_global(sift_workspace: Path):
    """Test global SfM on a small set of images.

    The global mapper is COLMAP's, run through pycolmap, so the file records
    COLMAP at pycolmap's version, and `algorithm: global` in its tool options.
    """
    # Run global SfM
    output_path = sift_workspace / "test_global.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "solve",
            "-g",
            "--output",
            str(output_path),
            str(sift_workspace),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Running global SfM with COLMAP's global mapper..." in result.output
    assert "Found reconstruction" in result.output
    assert output_path.exists()

    import pycolmap

    from sfmtool.fileio import read_sfmr_metadata

    meta = read_sfmr_metadata(str(output_path))
    assert meta["tool"] == "colmap"
    assert meta["tool_version"] == pycolmap.__version__
    assert meta["tool_options"]["algorithm"] == "global"


def test_solve_from_matches(exhaustive_matches: Path):
    """Test solving from a pre-computed .matches file."""
    output_path = exhaustive_matches.parent / "from_matches.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "solve",
            "-i",
            "--output",
            str(output_path),
            str(exhaustive_matches),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()


def test_solve_from_matches_with_range(exhaustive_matches: Path, tmp_path: Path):
    """`--range` on the .matches solve path restricts which images/pairs are
    written to the COLMAP DB.

    The range is images 1-8, of which the mapper registers at least 6. Of images
    5-12 it registers 2 or 3 on most runs, and with small changes of the pixels
    it can find no model at all."""
    import re
    import sqlite3
    from contextlib import closing

    colmap_dir = tmp_path / "colmap"
    output_path = exhaustive_matches.parent / "from_matches_range.sfmr"
    # The 17 images are numbered 1..17; keep 1..8 (8 images).
    result = CliRunner().invoke(
        main,
        [
            "solve",
            "-i",
            "--range",
            "1-8",
            "--colmap-dir",
            str(colmap_dir),
            "--output",
            str(output_path),
            str(exhaustive_matches),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()
    # Summary line reflects the filtered counts, not the full .matches payload.
    assert "filtered from 17" in result.output
    # 8 images → C(8, 2) = 28 possible pairs (upper bound).
    m = re.search(r"Pairs: (\d+) \(filtered from (\d+)\)", result.output)
    assert m is not None, result.output
    kept_pairs, full_pairs = int(m.group(1)), int(m.group(2))
    assert 0 < kept_pairs <= 28
    assert kept_pairs < full_pairs

    # The database holds the images of the range and the pairs between them. A
    # pair with no inlier match has a row in the database too, which pycolmap's
    # `read_two_view_geometries` leaves out, so the rows are counted by SQL.
    with closing(sqlite3.connect(colmap_dir / "database.db")) as db:
        names = sorted(
            Path(name).name for (name,) in db.execute("SELECT name FROM images")
        )
        (match_rows,) = db.execute("SELECT COUNT(*) FROM matches").fetchone()
        (geometry_rows,) = db.execute(
            "SELECT COUNT(*) FROM two_view_geometries"
        ).fetchone()
    assert names == [f"seoul_bull_sculpture_{i:02d}.jpg" for i in range(1, 9)]
    assert match_rows == kept_pairs
    assert geometry_rows == kept_pairs


def test_solve_from_derived_cluster_matches(
    cluster_matches_workspace: tuple[Path, Path],
):
    """The dataset-script recipe: sfmtool SIFT, track-cluster matching, derive
    the verified pairwise+TVG file, then solve from that."""
    workspace_dir, clusters_path = cluster_matches_workspace

    matches_path = workspace_dir / "tvg-matches" / "seoul_bull.matches"
    result = CliRunner().invoke(
        main,
        [
            "match",
            "--derive-pairs",
            str(clusters_path),
            "--output",
            str(matches_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert matches_path.exists()

    output_path = workspace_dir / "from_cluster.sfmr"
    result = CliRunner().invoke(
        main,
        [
            "solve",
            "-i",
            "--seed",
            "42",
            "--output",
            str(output_path),
            str(matches_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()

    from sfmtool.reconstruction import SfmrReconstruction

    recon = SfmrReconstruction.load(output_path)
    assert recon.image_count > 0
    assert recon.point_count > 0


def test_solve_from_bare_cluster_matches_rejected(
    cluster_matches_workspace: tuple[Path, Path],
):
    """A clusters file carries no two-view geometries, which the mapper reads
    its correspondence graph from; solve says so and names the fix."""
    _, clusters_path = cluster_matches_workspace

    result = CliRunner().invoke(main, ["solve", "-i", str(clusters_path)])
    assert result.exit_code != 0
    assert "carries no two-view geometries" in result.output
    assert "sfm match --derive-pairs" in result.output


def test_resolve_output_path_explicit(tmp_path: Path):
    """Explicit --output: recon 0 gets the exact path, subsequent recons
    get `-N` before the suffix."""
    from sfmtool._incremental_sfm import _resolve_output_path

    explicit = tmp_path / "mine.sfmr"
    images = [Path("img_1.jpg"), Path("img_2.jpg")]

    p0 = _resolve_output_path(
        saved_paths=[],
        explicit_output=explicit,
        recon_image_paths=images,
        sfmr_dir=None,
        workspace_dir=tmp_path,
    )
    p1 = _resolve_output_path(
        saved_paths=[p0],
        explicit_output=explicit,
        recon_image_paths=images,
        sfmr_dir=None,
        workspace_dir=tmp_path,
    )
    p2 = _resolve_output_path(
        saved_paths=[p0, p1],
        explicit_output=explicit,
        recon_image_paths=images,
        sfmr_dir=None,
        workspace_dir=tmp_path,
    )
    assert p0 == explicit
    assert p1 == tmp_path / "mine-1.sfmr"
    assert p2 == tmp_path / "mine-2.sfmr"


def test_resolve_output_path_passes_over_a_link_to_nothing(tmp_path: Path):
    from sfmtool._incremental_sfm import _resolve_output_path

    from .conftest import link_directory

    (tmp_path / "target").mkdir()
    link_directory(tmp_path / "target", tmp_path / "mine-1.sfmr")
    (tmp_path / "target").rmdir()

    path = _resolve_output_path(
        saved_paths=[tmp_path / "mine.sfmr"],
        explicit_output=tmp_path / "mine.sfmr",
        recon_image_paths=[],
        sfmr_dir=None,
        workspace_dir=tmp_path,
    )
    assert path == tmp_path / "mine-2.sfmr"


def test_resolve_output_path_auto_per_recon(tmp_path: Path):
    """Auto-name: each reconstruction gets its own descriptor reflecting the
    images actually present in that reconstruction."""
    from sfmtool._incremental_sfm import _resolve_output_path

    sfmr_dir = tmp_path / "sfmr"

    # Recon 0: three frames that form a small sub-range (1-3).
    recon0_images = [Path(f"KerryPark_{n}.jpg") for n in (1, 2, 3)]
    p0 = _resolve_output_path(
        saved_paths=[],
        explicit_output=None,
        recon_image_paths=recon0_images,
        sfmr_dir=sfmr_dir,
        workspace_dir=tmp_path,
    )
    assert "KerryPark_1-3" in p0.name
    # Touch the file so the counter advances for the next call.
    p0.parent.mkdir(parents=True, exist_ok=True)
    p0.touch()

    # Recon 1: the other 98 frames. Descriptor reflects 4..101, not the
    # full input range.
    recon1_images = [Path(f"KerryPark_{n}.jpg") for n in range(4, 102)]
    p1 = _resolve_output_path(
        saved_paths=[p0],
        explicit_output=None,
        recon_image_paths=recon1_images,
        sfmr_dir=sfmr_dir,
        workspace_dir=tmp_path,
    )
    assert "KerryPark_4-101" in p1.name
    assert p1 != p0


class _FakeRecon:
    """Stand-in for a Rust SfmrReconstruction that records where it was saved,
    and writes its index there."""

    def __init__(self, idx: str, image_count: int, saved: dict[str, Path]):
        self._idx = idx
        self._saved = saved
        self.camera_count = 1
        self.image_count = image_count
        self.point_count = 10

    def save(self, path):
        self._saved[self._idx] = Path(path)
        Path(path).write_text(f"model {self._idx}")


def _models_without_cameras(count: int) -> dict:
    """What the mapper returns, for a test whose models are read from fakes of
    the files on disk: the save path only checks the cameras of these."""
    return {idx: SimpleNamespace(cameras={}, images={}) for idx in range(count)}


def _patch_save_reconstructions(monkeypatch, fake_models: dict[str, dict]):
    """Patch the disk/convert dependencies of `_save_reconstructions`.

    `fake_models` maps a model index (as a string, matching the on-disk
    subdirectory name) to a dict with `image_names`, `positions_xyz`,
    `track_image_indexes` and `cameras`. Returns the `saved` dict that the
    fake reconstructions record their output paths into.
    """
    import sfmtool._sfmtool.fileio as _sfmtool_fileio
    from sfmtool import _incremental_sfm

    def fake_read(recon_dir):
        return fake_models[Path(recon_dir).name]

    saved: dict[str, Path] = {}

    def fake_convert(recon_dir, image_dir, metadata, classify_infinity=True):
        name = Path(recon_dir).name
        return _FakeRecon(name, len(fake_models[name]["image_names"]), saved)

    monkeypatch.setattr(_sfmtool_fileio, "read_colmap_binary", fake_read)
    monkeypatch.setattr(_incremental_sfm, "colmap_binary_to_rust_sfmr", fake_convert)
    monkeypatch.setattr(_incremental_sfm, "build_metadata", lambda **kwargs: {})
    return saved


def test_save_reconstructions_skips_empty_and_orders_largest_first(
    tmp_path: Path, monkeypatch
):
    """A degenerate 0-point model must not abort the solve, must not be saved,
    and the largest surviving model claims the explicit `--output` slot."""
    from sfmtool._incremental_sfm import _save_reconstructions

    fake_models = {
        # model 0: degenerate fragment the mapper abandoned (0 points).
        "0": {
            "image_names": ["a.jpg", "b.jpg"],
            "positions_xyz": [],
            "track_image_indexes": [],
            "cameras": [object()],
        },
        # model 1: a small real model (3 images).
        "1": {
            "image_names": ["c.jpg", "d.jpg", "e.jpg"],
            "positions_xyz": [(0.0, 0.0, 0.0)] * 4,
            "track_image_indexes": [0] * 8,
            "cameras": [object()],
        },
        # model 2: the real reconstruction (6 images) at a *higher* index.
        "2": {
            "image_names": [f"img{i}.jpg" for i in range(6)],
            "positions_xyz": [(0.0, 0.0, 0.0)] * 20,
            "track_image_indexes": [0] * 40,
            "cameras": [object()],
        },
    }
    saved = _patch_save_reconstructions(monkeypatch, fake_models)

    image_dir = tmp_path / "images"
    explicit = tmp_path / "out.sfmr"

    primary = _save_reconstructions(
        _models_without_cameras(3),
        has_rig=False,
        reconstruction_path=tmp_path / "reconstruction",
        image_dir=image_dir,
        workspace_dir=tmp_path,
        features={},
        tool_name="colmap",
        tool_options={},
        explicit_output=explicit,
        sfmr_dir=None,
        detect_infinity=False,
    )

    # The degenerate model is skipped, never written.
    assert "0" not in saved
    # Largest model (idx 2, 6 images) gets the explicit --output and is primary.
    assert saved["2"] == explicit
    assert primary == explicit
    # The smaller surviving model lands under the `-1` sibling name.
    assert saved["1"] == tmp_path / "out-1.sfmr"


def test_save_reconstructions_replaces_only_the_named_output(
    tmp_path: Path, monkeypatch, capsys
):
    """The first model replaces the file `--output` names. The others take the
    `-N` names that are free, in order, and leave the files at the rest."""
    from sfmtool._incremental_sfm import _save_reconstructions

    fake_models = {
        str(idx): {
            "image_names": [f"{idx}_{i}.jpg" for i in range(9 - idx)],
            "positions_xyz": [(0.0, 0.0, 0.0)],
            "track_image_indexes": [0],
            "cameras": [object()],
        }
        for idx in range(3)
    }
    _patch_save_reconstructions(monkeypatch, fake_models)
    for name in ("out", "out-1", "out-3"):
        (tmp_path / f"{name}.sfmr").write_text("earlier")

    primary = _save_reconstructions(
        _models_without_cameras(3),
        has_rig=False,
        reconstruction_path=tmp_path / "reconstruction",
        image_dir=tmp_path / "images",
        workspace_dir=tmp_path,
        features={},
        tool_name="colmap",
        tool_options={},
        explicit_output=tmp_path / "out.sfmr",
        sfmr_dir=None,
        detect_infinity=False,
    )

    assert primary == tmp_path / "out.sfmr"
    assert {p.name: p.read_text() for p in tmp_path.glob("*.sfmr")} == {
        "out.sfmr": "model 0",
        "out-1.sfmr": "earlier",
        "out-2.sfmr": "model 1",
        "out-3.sfmr": "earlier",
        "out-4.sfmr": "model 2",
    }
    output = capsys.readouterr().out
    assert "Passing over names that already exist: out-1.sfmr\n" in output
    assert "Passing over names that already exist: out-3.sfmr\n" in output


def test_save_reconstructions_all_degenerate_raises(tmp_path: Path, monkeypatch):
    """If every model is degenerate, the solve still raises (nothing to save)."""
    from sfmtool._incremental_sfm import _save_reconstructions

    fake_models = {
        "0": {
            "image_names": ["a.jpg", "b.jpg"],
            "positions_xyz": [],
            "track_image_indexes": [],
            "cameras": [object()],
        },
    }
    _patch_save_reconstructions(monkeypatch, fake_models)

    with pytest.raises(RuntimeError, match="No 3D points found"):
        _save_reconstructions(
            _models_without_cameras(1),
            has_rig=False,
            reconstruction_path=tmp_path / "reconstruction",
            image_dir=tmp_path / "images",
            workspace_dir=tmp_path,
            features={},
            tool_name="colmap",
            tool_options={},
            explicit_output=None,
            sfmr_dir=None,
            detect_infinity=False,
        )


class _FakePycolmapRecon:
    """Stand-in for a `pycolmap.Reconstruction` on the rig save path.

    The rig branch reads counts off the live object (`.images`, `.points3D`
    with per-point `.track.elements`, `.cameras`) rather than a
    `read_colmap_binary` dict, so it needs its own fake. `test_idx` lets the
    patched converter recover which model it was handed.
    """

    def __init__(self, test_idx: str, image_names: list[str], obs_per_point: list[int]):
        self.test_idx = test_idx
        self.images = {i: SimpleNamespace(name=n) for i, n in enumerate(image_names)}
        self.points3D = {
            i: SimpleNamespace(track=SimpleNamespace(elements=[None] * obs))
            for i, obs in enumerate(obs_per_point)
        }
        self.cameras = {}


def _patch_save_reconstructions_rig(monkeypatch):
    """Patch the convert/metadata dependencies of the rig save path."""
    from sfmtool import _incremental_sfm

    saved: dict[str, Path] = {}

    def fake_convert(recon, image_dir, metadata, classify_infinity=True):
        return _FakeRecon(recon.test_idx, len(recon.images), saved)

    monkeypatch.setattr(_incremental_sfm, "pycolmap_to_rust_sfmr", fake_convert)
    monkeypatch.setattr(_incremental_sfm, "build_metadata", lambda **kwargs: {})
    return saved


def test_save_reconstructions_rig_skips_empty_and_orders_largest_first(
    tmp_path: Path, monkeypatch
):
    """Same skip-and-order guarantees on the rig path, which reads model stats
    from live pycolmap objects rather than the COLMAP binary dict."""
    from sfmtool._incremental_sfm import _save_reconstructions

    saved = _patch_save_reconstructions_rig(monkeypatch)

    reconstructions = {
        # model 0: degenerate fragment (0 points).
        0: _FakePycolmapRecon("0", ["a.jpg", "b.jpg"], []),
        # model 1: a small real model (3 images).
        1: _FakePycolmapRecon("1", ["c.jpg", "d.jpg", "e.jpg"], [4, 4]),
        # model 2: the real reconstruction (6 images) at a *higher* index.
        2: _FakePycolmapRecon("2", [f"img{i}.jpg" for i in range(6)], [10, 10]),
    }
    explicit = tmp_path / "out.sfmr"

    primary = _save_reconstructions(
        reconstructions,
        has_rig=True,
        reconstruction_path=tmp_path / "reconstruction",
        image_dir=tmp_path / "images",
        workspace_dir=tmp_path,
        features={},
        tool_name="colmap",
        tool_options={"rig_aware": True},
        explicit_output=explicit,
        sfmr_dir=None,
        detect_infinity=False,
    )

    # The degenerate rig model is skipped, never written.
    assert "0" not in saved
    # Largest model (idx 2, 6 images) gets the explicit --output and is primary.
    assert saved["2"] == explicit
    assert primary == explicit
    # The smaller surviving model lands under the `-1` sibling name.
    assert saved["1"] == tmp_path / "out-1.sfmr"


def _write_mapper_models(
    reconstruction_path: Path, models: list[tuple[int, int, float]]
) -> dict:
    """The mapper's output for `models`, one `(image count, point count, focal
    length)` each: the `pycolmap.Reconstruction`s by index, each also written to
    its own subdirectory of `reconstruction_path`."""
    import pycolmap

    reconstructions = {}
    for idx, (image_count, point_count, focal_length) in enumerate(models):
        options = pycolmap.SyntheticDatasetOptions()
        options.num_rigs = 1
        options.num_cameras_per_rig = 1
        options.num_frames_per_rig = image_count
        options.num_points3D = point_count
        reconstruction = pycolmap.synthesize_dataset(options)
        (camera,) = reconstruction.cameras.values()
        camera.params = [focal_length, *camera.params[1:]]
        model_dir = reconstruction_path / str(idx)
        model_dir.mkdir(parents=True)
        reconstruction.write_binary(str(model_dir))
        reconstructions[idx] = reconstruction
    return reconstructions


def _save_mapper_models(tmp_path: Path, reconstructions: dict, has_rig: bool) -> Path:
    """`_save_reconstructions` of `_write_mapper_models`' output, to `out.sfmr`."""
    from sfmtool._incremental_sfm import _save_reconstructions

    return _save_reconstructions(
        reconstructions,
        has_rig=has_rig,
        reconstruction_path=tmp_path / "reconstruction",
        image_dir=tmp_path / "images",
        workspace_dir=tmp_path,
        features={},
        tool_name="colmap",
        tool_options={},
        explicit_output=tmp_path / "out.sfmr",
        sfmr_dir=None,
        detect_infinity=False,
    )


def _patch_converters(monkeypatch, reconstructions: dict) -> dict[str, Path]:
    """Replace the two conversions, which need the images' `.sift` files, and
    return the dict that records each saved model's output path by its index.
    The cameras are still read and checked by the real code."""
    from sfmtool import _incremental_sfm

    saved: dict[str, Path] = {}

    def fake_binary(recon_dir, image_dir, metadata, classify_infinity=True):
        idx = Path(recon_dir).name
        return _FakeRecon(idx, len(reconstructions[int(idx)].images), saved)

    def fake_pycolmap(recon, image_dir, metadata, classify_infinity=True):
        (idx,) = (i for i, r in reconstructions.items() if r is recon)
        return _FakeRecon(str(idx), len(recon.images), saved)

    monkeypatch.setattr(_incremental_sfm, "colmap_binary_to_rust_sfmr", fake_binary)
    monkeypatch.setattr(_incremental_sfm, "pycolmap_to_rust_sfmr", fake_pycolmap)
    monkeypatch.setattr(_incremental_sfm, "build_metadata", lambda **kwargs: {})
    return saved


@pytest.mark.parametrize("has_rig", [False, True])
def test_save_reconstructions_skips_a_model_with_a_refused_camera(
    tmp_path: Path, monkeypatch, capsys, has_rig: bool
):
    """A model whose focal length COLMAP left negative is skipped with a warning,
    and the largest of the others takes `--output`, though the bad one is larger."""
    reconstructions = _write_mapper_models(
        tmp_path / "reconstruction", [(3, 10, 900.0), (6, 10, -5.5), (4, 10, 900.0)]
    )
    saved = _patch_converters(monkeypatch, reconstructions)

    primary = _save_mapper_models(tmp_path, reconstructions, has_rig)

    assert primary == tmp_path / "out.sfmr"
    assert saved == {"2": tmp_path / "out.sfmr", "0": tmp_path / "out-1.sfmr"}
    warnings = [
        line for line in capsys.readouterr().out.splitlines() if "Warning" in line
    ]
    assert warnings == [
        "Warning: skipping model 1 (6 image(s)), which has a camera that cannot be "
        "saved: camera 1: invalid parameter 'focal_length' for camera model "
        "'SIMPLE_RADIAL': -5.5 is not positive and finite"
    ]


@pytest.mark.parametrize("has_rig", [False, True])
@pytest.mark.parametrize("with_empty", [False, True])
def test_save_reconstructions_says_why_no_model_is_left(
    tmp_path: Path, monkeypatch, has_rig: bool, with_empty: bool
):
    """When every model is skipped and a camera was refused, the error is one
    line that gives that reason, and the count of models with no points."""
    models = [(3, 10, -5.5)] + [(2, 0, 900.0)] * with_empty
    reconstructions = _write_mapper_models(tmp_path / "reconstruction", models)
    saved = _patch_converters(monkeypatch, reconstructions)

    with pytest.raises(RuntimeError) as error:
        _save_mapper_models(tmp_path, reconstructions, has_rig)

    expected = (
        "No model can be saved. Models with a camera that cannot be saved: 1 "
        "(model 0, camera 1: invalid parameter 'focal_length' for camera model "
        "'SIMPLE_RADIAL': -5.5 is not positive and finite)."
    )
    if with_empty:
        expected += " Models with no 3D points: 1."
    assert str(error.value) == expected
    assert saved == {}


def test_save_reconstructions_does_not_skip_an_unreadable_model(
    tmp_path: Path, monkeypatch
):
    """Only a refused camera skips a model: a model whose files cannot be read
    stops the command, even beside a good one."""
    reconstructions = _write_mapper_models(
        tmp_path / "reconstruction", [(3, 10, 900.0), (4, 10, 900.0)]
    )
    _patch_converters(monkeypatch, reconstructions)
    (tmp_path / "reconstruction" / "1" / "images.bin").unlink()

    with pytest.raises(OSError, match="images.bin"):
        _save_mapper_models(tmp_path, reconstructions, has_rig=False)
