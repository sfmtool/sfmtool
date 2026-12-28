# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the `sfm motion` CLI command."""

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main

from .conftest import picture_bytes

SEOUL_BULL_DIR = (
    Path(__file__).parent.parent / "test-data" / "images" / "seoul_bull_sculpture"
)


@pytest.fixture
def runner():
    return CliRunner()


# --- Error handling ---


def test_no_paths(runner):
    """No arguments produces a usage error."""
    result = runner.invoke(main, ["motion"])
    assert result.exit_code != 0
    assert "Must provide" in result.output


def test_sfmr_invalid_file(runner, tmp_path):
    """Passing an invalid .sfmr file gives an error."""
    fake_sfmr = tmp_path / "test.sfmr"
    fake_sfmr.touch()
    result = runner.invoke(main, ["motion", str(fake_sfmr)])
    assert result.exit_code != 0


def test_no_images_found(runner, tmp_path):
    """Empty directory produces an error."""
    result = runner.invoke(main, ["motion", str(tmp_path)])
    assert result.exit_code != 0
    assert "No image files found" in result.output


def test_single_image_no_sequence(runner, tmp_path):
    """A single image can't form a sequence — error."""
    import shutil

    src = SEOUL_BULL_DIR / "seoul_bull_sculpture_01.jpg"
    shutil.copy(src, tmp_path / "img_01.jpg")
    result = runner.invoke(main, ["motion", str(tmp_path)])
    assert result.exit_code != 0
    assert "No numbered sequences" in result.output


def test_non_sequential_images(runner, tmp_path):
    """Images without numbered names produce a no-sequence error."""
    import shutil

    for name in ("alpha.jpg", "beta.jpg", "gamma.jpg"):
        shutil.copy(SEOUL_BULL_DIR / "seoul_bull_sculpture_01.jpg", tmp_path / name)
    result = runner.invoke(main, ["motion", str(tmp_path)])
    assert result.exit_code != 0
    assert "No numbered sequences" in result.output


# --- Analysis with stride 1 (default) ---


def test_stride_1_analysis(runner):
    """Default stride=1 on 3 frames: checks output structure, tile grids,
    histograms, stride-2 comparison, and summary."""
    result = runner.invoke(
        main,
        [
            "motion",
            str(SEOUL_BULL_DIR),
            "-r",
            "1-3",
            "--no-adaptive",
            "--initial-stride",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output

    out = result.output
    # Sequence detection
    assert "Found 3 images in 1 sequence" in out
    assert "Analyzing sequence:" in out

    # Every frame sampled (stride=1 advances by 1)
    assert "Frame 1:" in out
    assert "Frame 2:" in out

    # Local and stride flow reported
    assert "Local:" in out
    assert "Stride:" in out

    # Stride-2 comparison: from frame 1 targets frame 3
    assert "seoul_bull_sculpture_03.jpg" in out

    # Tile magnitude grids and difference
    assert "tile magnitudes" in out.lower()
    assert "Difference" in out

    # In-bounds percentage
    assert "in bounds" in out.lower()

    # Direction histogram box characters
    assert "\u2502" in out

    # Summary present
    assert "Summary:" in out


# --- Fixed stride ---


def test_fixed_stride(runner):
    """--no-adaptive with stride 2: samples at frame 1 and 3, no stride changes."""
    result = runner.invoke(
        main,
        [
            "motion",
            str(SEOUL_BULL_DIR),
            "-r",
            "1-4",
            "--initial-stride",
            "2",
            "--no-adaptive",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Frame 1:" in result.output
    assert "Frame 3:" in result.output
    # No stride change messages
    assert "\u2193 stride" not in result.output
    assert "\u2191 stride" not in result.output


# --- Adaptive stride ---


def test_adaptive_stride(runner):
    """Adaptive stride on 8 frames runs to completion with summary."""
    result = runner.invoke(
        main,
        ["motion", str(SEOUL_BULL_DIR), "-r", "1-8"],
    )
    assert result.exit_code == 0, result.output
    assert "Found 8 images in 1 sequence" in result.output
    assert "Frame 1:" in result.output
    assert "Summary:" in result.output


# --- Flow image saving ---


def test_save_flow_dir(runner, tmp_path):
    """--save-flow-dir saves valid flow color images with correct naming."""
    flow_dir = tmp_path / "flows"
    result = runner.invoke(
        main,
        [
            "motion",
            str(SEOUL_BULL_DIR),
            "-r",
            "1-3",
            "--no-adaptive",
            "--initial-stride",
            "1",
            "--save-flow-dir",
            str(flow_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert flow_dir.exists()

    saved_files = sorted(flow_dir.glob("*.jpg"))
    assert len(saved_files) > 0

    # Naming convention: {seq_name}_from_{N}_to_{M}.jpg
    names = [f.name for f in saved_files]
    assert any("seoul_bull_sculpture" in n for n in names)
    assert any("_from_" in n and "_to_" in n for n in names)

    # Files are valid JPEGs with nonzero content
    for jpg in saved_files:
        assert jpg.stat().st_size > 1000, f"{jpg.name} is suspiciously small"


# --- Sequences of several directories ---


def _small_frames(directory, names):
    """Write a small photograph of a texture under each name, the texture
    moved by one more pixel each time."""
    from sfmtool.fileio import write_image_rgb

    directory.mkdir(parents=True, exist_ok=True)
    coarse = np.random.default_rng(0).integers(0, 256, (12, 16, 3), dtype=np.uint8)
    texture = coarse.repeat(8, axis=0).repeat(8, axis=1)
    for shift, name in enumerate(names):
        write_image_rgb(
            directory / name, np.ascontiguousarray(texture[:64, shift : shift + 96])
        )


def _empty_files(directory, names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"")


@pytest.fixture
def recorded_sequences(monkeypatch):
    """Replace the flow analysis by a record of each sequence it is handed."""
    calls = []

    def record(paths, *, frame_numbers, sequence_name, **kwargs):
        calls.append((sequence_name, frame_numbers, list(paths)))
        return []

    monkeypatch.setattr("sfmtool.motion.image_sequence.analyze_image_sequence", record)
    return calls


def test_same_file_names_in_two_directories_are_two_sequences(runner, tmp_path):
    """Both directories' frames are analyzed, each sequence is named by its
    directory in the output and the report, and each has its own flow images."""
    names = [f"frame_{n:02d}.png" for n in (1, 2, 3)]
    _small_frames(tmp_path / "in" / "x", names)
    _small_frames(tmp_path / "in" / "y", names)
    flows, report_path = tmp_path / "flows", tmp_path / "report.json"
    args = ["motion", str(tmp_path / "in"), "--no-adaptive"]
    args += ["--save-flow-dir", str(flows), "--json", str(report_path)]
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output

    lines = result.output.splitlines()
    assert "Found 6 images in 2 sequence(s)" in lines
    assert [line for line in lines if line.startswith("Analyzing")] == [
        "Analyzing sequence: x/frame_%02d.png (3 frames)",
        "Analyzing sequence: y/frame_%02d.png (3 frames)",
    ]
    assert "Skipping" not in result.output

    sequences = json.loads(report_path.read_text(encoding="utf-8"))["sequences"]
    assert [(s["pattern"], s["name"], s["sample_count"]) for s in sequences] == [
        ("x/frame_%02d.png", "x/frame", 2),
        ("y/frame_%02d.png", "y/frame", 2),
    ]

    pictures = picture_bytes(flows)
    assert sorted(pictures) == [
        f"{d}/frame_from_{pair}.jpg"
        for d in ("x", "y")
        for pair in ("1_to_2", "1_to_3", "2_to_3")
    ]
    # A second run into the marked directory.
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    assert picture_bytes(flows) == pictures


def test_sequences_of_one_directory_do_not_share_flow_images(runner, tmp_path):
    """Two sequences whose names agree up to the number are named by their
    whole patterns, so neither replaces the other's flow images."""
    images = tmp_path / "in"
    _small_frames(images, [f"frame_{n:02d}.png" for n in (1, 2, 3)])
    _small_frames(images, [f"frame_{n:02d}.jpg" for n in (1, 2, 3)])
    flows = tmp_path / "flows"
    result = runner.invoke(
        main, ["motion", str(images), "--no-adaptive", "--save-flow-dir", str(flows)]
    )
    assert result.exit_code == 0, result.output
    assert sorted(picture_bytes(flows)) == [
        f"frame_%02d.{ext}_from_{pair}.jpg"
        for ext in ("jpg", "png")
        for pair in ("1_to_2", "1_to_3", "2_to_3")
    ]


def test_a_file_name_with_a_pattern_in_it_keeps_the_names_distinct(
    runner, tmp_path, recorded_sequences
):
    """A sequence whose name up to the number is the pattern that another
    sequence has as its name is named by its own pattern."""
    for name in ("f_{:02d}.jpg", "F_{:02d}.png", "f_%02d.jpg_{:02d}.jpg"):
        _empty_files(tmp_path, [name.format(n) for n in (1, 2, 3)])
    result = runner.invoke(main, ["motion", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert sorted(name for name, _, _ in recorded_sequences) == [
        "F_%02d.png",
        "f_%02d.jpg",
        "f_%02d.jpg_%02d.jpg",
    ]


@pytest.mark.parametrize(
    "numbers, sequence, skipped",
    [
        (["1", "2", "03", "004", "005", "006"], ["004", "005", "006"], "1 2 03"),
        (["1", "2", "3", "04", "05"], ["1", "2", "3"], "04 05"),
    ],
)
def test_too_few_images_of_one_padding_are_named(
    runner, tmp_path, recorded_sequences, numbers, sequence, skipped
):
    """Numbers padded to different widths make different sequences, and a
    width with fewer than three images makes none."""
    _empty_files(tmp_path, [f"f_{n}.png" for n in numbers])
    result = runner.invoke(main, ["motion", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert f"Found {len(sequence)} images in 1 sequence(s)" in result.output
    names = ", ".join(sorted(f"f_{n}.png" for n in skipped.split()))
    assert f"at least three images: {names}\n" in result.output
    assert [[p.name for p in paths] for _, _, paths in recorded_sequences] == [
        [f"f_{n}.png" for n in sequence]
    ]


def test_three_images_of_two_paddings_are_no_sequence(runner, tmp_path):
    """Three images do not make a sequence when no padding covers them all."""
    _empty_files(tmp_path, ["f_1.png", "f_2.png", "f_03.png"])
    result = runner.invoke(main, ["motion", str(tmp_path)])
    assert result.exit_code != 0
    assert "No numbered sequences" in result.output


def test_directories_with_different_frame_numbers_are_not_joined(
    runner, tmp_path, recorded_sequences, monkeypatch
):
    """One directory's frames never continue another's, whether the paths are
    relative, absolute or nested."""
    _empty_files(tmp_path / "x", [f"frame_{n:02d}.jpg" for n in (1, 2, 10)])
    _empty_files(tmp_path / "x" / "sub", [f"frame_{n:02d}.jpg" for n in (4, 5, 6)])
    _empty_files(tmp_path / "y", [f"frame_{n:02d}.jpg" for n in (7, 8, 9)])
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(main, ["motion", "x", str(tmp_path / "y")])
    assert result.exit_code == 0, result.output
    assert [
        (name, numbers, {p.resolve().parent for p in paths})
        for name, numbers, paths in recorded_sequences
    ] == [
        ("x/frame", [1, 2, 10], {(tmp_path / "x").resolve()}),
        ("x/sub/frame", [4, 5, 6], {(tmp_path / "x" / "sub").resolve()}),
        ("y/frame", [7, 8, 9], {(tmp_path / "y").resolve()}),
    ]


def test_images_in_no_sequence_are_named(runner, tmp_path, recorded_sequences):
    """Images the command does not analyze are counted and named, and are not
    in the count of images found."""
    _empty_files(tmp_path / "x", [f"frame_{n:02d}.jpg" for n in (1, 2, 3)])
    _empty_files(tmp_path / "x", ["cover.jpg"])
    _empty_files(tmp_path / "y", ["frame_04.jpg", "frame_05.jpg"])
    result = runner.invoke(main, ["motion", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "Found 3 images in 1 sequence(s)" in result.output
    assert (
        "Skipping 3 images in no numbered sequence of at least three images: "
        "x/cover.jpg, y/frame_04.jpg, y/frame_05.jpg\n" in result.output
    )
    assert [name for name, _, _ in recorded_sequences] == ["x/frame"]


def test_one_directory_is_named_by_its_file_names(runner, tmp_path, recorded_sequences):
    """Images of one directory give the pattern and name without a directory,
    and a `%` in a file name is part of the name."""
    _empty_files(tmp_path / "x", [f"50%_frame_{n:02d}.jpg" for n in (1, 2, 3)])
    result = runner.invoke(main, ["motion", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "Analyzing sequence: 50%_frame_%02d.jpg (3 frames)" in result.output
    assert [name for name, _, _ in recorded_sequences] == ["50%_frame"]


# --- Reconstruction analysis ---


def _make_discontinuous_recon(sfmr_path, *, translate=None, rotate_deg=None):
    """Load a reconstruction and introduce a pose discontinuity at image 10->11.

    Shifts or rotates the poses of images 11-17 to create an artificial break.
    Returns the modified reconstruction (not saved to disk).
    """
    from sfmtool.reconstruction import SfmrReconstruction
    from sfmtool.geometry import RotQuaternion, Se3Transform

    recon = SfmrReconstruction.load(sfmr_path)
    image_names = recon.image_names
    quats = recon.quaternions_wxyz.copy()
    trans = recon.translations.copy()

    # Build Se3Transform for the perturbation
    if translate is not None:
        xform = Se3Transform(translation=np.array(translate, dtype=np.float64))
    elif rotate_deg is not None:
        xform = Se3Transform.from_axis_angle(
            np.array([0.0, 0.0, 1.0]), np.radians(rotate_deg)
        )
    else:
        raise ValueError("must specify translate or rotate_deg")

    # Apply to images whose number is >= 11
    from sfmtool.workspace import number_from_filename

    for i in range(recon.image_count):
        num = number_from_filename(image_names[i])
        if num is not None and num >= 11:
            # Transform the world-to-camera pose: new_pose = pose @ xform_inv
            # Equivalently, transform camera center in world space.
            q = RotQuaternion.from_wxyz_array(quats[i])
            center = q.camera_center(trans[i])

            # Apply world-space transform to center and rotation
            new_center = xform.apply_to_point(center)
            new_q = xform.rotation @ q

            # Convert back to world-to-camera (t = -R @ C)
            R = np.array(new_q.to_rotation_matrix())
            new_t = -R @ new_center
            quats[i] = new_q.to_wxyz_array()
            trans[i] = new_t

    return recon.clone_with_changes(quaternions_wxyz=quats, translations=trans)


def test_recon_no_discontinuity(seoul_bull_workspace):
    """Unmodified reconstruction has no discontinuities."""
    from sfmtool.motion.recon_discontinuity import analyze_reconstruction
    from sfmtool.reconstruction import SfmrReconstruction

    recon = SfmrReconstruction.load(seoul_bull_workspace)
    results = analyze_reconstruction(recon)
    assert len(results) == 1
    assert len(results[0]["core_edges"]) == 0


def _assert_break_detected_at_10_11(results, evidence_kind):
    """Assert the 10->11 break is detected and chosen as the core edge.

    ``_make_discontinuous_recon`` breaks the sequence between frames 10 and
    11, so edge (10, 11) must carry evidence of kind ``evidence_kind``
    (``.r`` rotation / ``.t`` translation). Its neighbours get flagged too,
    since even the nearest extrapolation points straddle the break, and
    ``_select_core_edges`` keeps only one edge per cluster, ranked by flag
    count then by fewest shared 3D points. The true break collects evidence
    from both sides (frame 10's ``R`` and frame 11's ``L`` extrapolations)
    while each neighbour collects it from one side only, so (10, 11) must win
    that ranking. The fixture's poses are the ground truth's, fixed on every
    run, so the ranking is deterministic.
    """
    assert len(results) == 1
    seq_frm = results[0]["seq_frame_numbers"]

    def frames(edge):
        return (seq_frm[edge[0]], seq_frm[edge[1]])

    flagged = {frames(e): ev for e, ev in results[0]["flagged_edges"].items()}
    assert (10, 11) in flagged, f"true break not flagged; flagged={sorted(flagged)}"
    assert any(evidence_kind in e for e in flagged[(10, 11)]), flagged[(10, 11)]

    core_edges = results[0]["core_edges"]
    assert sorted(map(frames, core_edges)) == [(10, 11)]


def test_recon_translation_discontinuity(seoul_bull_workspace):
    """A large translation applied to images 11-17 creates a discontinuity
    at the 10->11 edge."""
    from sfmtool.motion.recon_discontinuity import analyze_reconstruction

    recon = _make_discontinuous_recon(
        seoul_bull_workspace,
        translate=[50.0, 0.0, 0.0],
    )
    results = analyze_reconstruction(recon)
    _assert_break_detected_at_10_11(results, ".t")


def test_recon_rotation_discontinuity(seoul_bull_workspace):
    """A large rotation applied to images 11-17 creates a discontinuity
    at the 10->11 edge."""
    from sfmtool.motion.recon_discontinuity import analyze_reconstruction

    recon = _make_discontinuous_recon(
        seoul_bull_workspace,
        rotate_deg=90.0,
    )
    results = analyze_reconstruction(recon)
    _assert_break_detected_at_10_11(results, ".r")


def test_recon_skips_unposed_images(seoul_bull_ground_truth_sfmr, capsys):
    """Images stored without a pose (non-finite rotation and translation) are
    left out of the analysis and counted in a message, rather than passed into
    the pose fits."""
    from sfmtool.motion.recon_discontinuity import analyze_reconstruction
    from sfmtool.reconstruction import SfmrReconstruction
    from sfmtool.workspace import number_from_filename

    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    quats = recon.quaternions_wxyz.copy()
    trans = recon.translations.copy()
    unposed = [
        i
        for i, name in enumerate(recon.image_names)
        if number_from_filename(name) in (5, 12)
    ]
    assert len(unposed) == 2
    quats[unposed] = np.nan
    trans[unposed] = np.nan
    recon = recon.clone_with_changes(quaternions_wxyz=quats, translations=trans)

    results = analyze_reconstruction(recon)

    assert "Skipping 2 unposed images" in capsys.readouterr().out
    assert len(results) == 1
    expected = [n for n in range(1, 18) if n not in (5, 12)]
    assert results[0]["seq_frame_numbers"] == expected


def test_recon_names_images_in_no_sequence(seoul_bull_ground_truth_sfmr, capsys):
    """Posed images whose names are in no numbered sequence of their directory
    are named, and a `%` in an image name does not hide its sequence."""
    from sfmtool.motion.recon_discontinuity import analyze_reconstruction
    from sfmtool.reconstruction import SfmrReconstruction

    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    names = [f"50%/frame_{n:02d}.jpg" for n in range(1, 16)]
    names += ["other/frame_16.jpg", "other/frame_17.jpg"]
    recon = recon.clone_with_changes(image_names=names)

    results = analyze_reconstruction(recon)

    assert (
        "Skipping 2 images in no numbered sequence of at least three images: "
        "other/frame_16.jpg, other/frame_17.jpg\n" in capsys.readouterr().out
    )
    assert [(r["sequence"], r["sequence_name"]) for r in results] == [
        ("50%/frame_%02d.jpg", "50%/frame")
    ]
    assert results[0]["seq_image_names"] == names[:15]


def test_recon_cli_with_sfmr(runner, seoul_bull_workspace):
    """The CLI accepts a .sfmr file and produces reconstruction analysis output."""
    result = runner.invoke(
        main,
        ["motion", str(seoul_bull_workspace)],
    )
    assert result.exit_code == 0, result.output
    assert "Reconstruction:" in result.output
    assert "Summary" in result.output
    assert "seoul_bull_sculpture" in result.output


def test_recon_cli_with_range(runner, seoul_bull_workspace):
    """The CLI --range flag filters images in reconstruction mode."""
    result = runner.invoke(
        main,
        [
            "motion",
            str(seoul_bull_workspace),
            "-r",
            "1-10",
        ],
    )
    assert result.exit_code == 0, result.output
    # Should only process frames 1-10, not enough for both L and R
    # (need 4+ frames, which we have), but should not mention frame 17
    assert "Reconstruction:" in result.output
    assert "seoul_bull_sculpture_17" not in result.output


def test_recon_two_sequences_report_each_section_in_full(
    runner, kerry_park_ground_truth_sfmr
):
    """With two sequences, the kerry rig's two sensors, each sequence's
    discontinuity table follows its own frame table before the next sequence
    begins, the table's header sits over its values, and the summary says that
    the signal counts are not a break count."""
    result = runner.invoke(main, ["motion", str(kerry_park_ground_truth_sfmr)])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()

    # Each line is looked up whole, so the pattern written with backslashes
    # (as summarize_paths_by_sequence gives it on Windows) is not found.
    def at(line):
        assert line in lines, f"{line!r} not in output"
        return lines.index(line)

    order = [
        at("Analyzing sequence: fisheye_left/frame_%02d.jpg (24 frames)"),
        at("  fisheye_left/frame: 2 discontinuities, 0 breaks"),
        at("Analyzing sequence: fisheye_right/frame_%02d.jpg (24 frames)"),
        at("  fisheye_right/frame: 2 discontinuities, 0 breaks"),
        at("Summary"),
    ]
    assert order == sorted(order)
    for discontinuities in order[1:4:2]:
        assert lines[discontinuities + 1].startswith(
            "    Break rule: RotR > 4 and SharedPts < "
        )
    assert "    Obs-count outlier (w=24):  z-score < -2.5" in lines

    # The header of each discontinuity table ends `SharedPts` where its rows'
    # shared counts end, and leaves `Dist` and `Rot`, which no signal has a
    # threshold on, unbracketed; 17->18 had both bracketed before.
    headers = [i for i, line in enumerate(lines) if line.lstrip().startswith("Edge ")]
    assert len(headers) == 2
    rows = []
    for h in headers:
        header = lines[h]
        shared_end = header.index("SharedPts") + len("SharedPts")
        rot_end = header.index(" Rot ") + len(" Rot")
        for row in lines[h + 2 : h + 4]:
            assert row[shared_end - 9 : shared_end].strip().isdigit(), row
            assert row[shared_end] == " ", row
            assert "<" not in row[:rot_end], row
            rows.append(row.split()[0])
    assert rows == ["5->6", "17->18", "5->6", "18->19"]

    summary = lines[order[-1] :]
    assert "Total: 4 discontinuities in 2 sequences, 0 breaks." in summary
    assert "  Found by one signal:          0" in summary
    assert "  Found by two or more signals: 4" in summary
    assert "Single-signal (low confidence)" not in result.output
    assert "high confidence" not in result.output
    text = " ".join(line.strip() for line in summary)
    assert "not whether it is a break" in text
    assert "the number of signals is not part of that rule" in text


def test_recon_every_sequence_skipped_gives_no_verdict(
    runner, seoul_bull_ground_truth_sfmr, tmp_path
):
    """With fewer than four images in its only sequence, nothing is analyzed,
    so the command prints no summary, no verdict and no JSON report."""
    json_out = tmp_path / "report.json"
    result = runner.invoke(
        main,
        [
            "motion",
            str(seoul_bull_ground_truth_sfmr),
            "-r",
            "1-3",
            "--json",
            str(json_out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "only 3 images (need at least 4)" in result.output
    assert "No sequence has the 4 images the analysis needs." in result.output
    assert "Summary" not in result.output
    assert "Verdict" not in result.output
    assert not json_out.exists()
