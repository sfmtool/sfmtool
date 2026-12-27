# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Insta360 .insv dual-fisheye video to rig image extraction.

Extracts frames from Insta360 .insv video files and splits them into
left and right fisheye image sequences for rig-aware SfM.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import click

from .._sfmtool.fileio import image_dimensions, read_image_rgb, write_image_rgb
from .._output_directory import require_no_rig_output
from .._video_frames import run_for_output

_FISHEYE_SENSOR_NAMES = ["fisheye_left", "fisheye_right"]

# Per-sensor frame filename template. The `%06d` field is both ffmpeg's
# output-template syntax and a `.camrig` frame field, so the same string
# names the extracted files and the rig's image pattern.
_INSV_FRAME_PATTERN = "frame_%06d.jpg"

# How many times ffprobe is run when what it printed is not whole.
_PROBE_ATTEMPTS = 3


def insv_camrig_path(insv_path: Path, output_dir: Path) -> Path:
    """The ``.camrig`` file `sfm insv2rig` writes for a video."""
    return output_dir / f"{insv_path.stem}.camrig"


def _ffmpeg_frame_output(directory: Path) -> str:
    """The ffmpeg output that names the frames `_INSV_FRAME_PATTERN` in
    ``directory``. ffmpeg reads the whole path as a pattern, so a ``%`` in the
    directory is doubled; it would otherwise name a different directory."""
    return str(directory).replace("%", "%%") + "/" + _INSV_FRAME_PATTERN


def _format_file_size(size_bytes: int) -> str:
    """Format a file size in human-readable form."""
    if size_bytes >= 1_000_000_000:
        return f"{size_bytes / 1_000_000_000:.1f} GB"
    if size_bytes >= 1_000_000:
        return f"{size_bytes / 1_000_000:.1f} MB"
    if size_bytes >= 1_000:
        return f"{size_bytes / 1_000:.1f} KB"
    return f"{size_bytes} bytes"


def _format_duration(seconds: float) -> str:
    """Format seconds as mm:ss or hh:mm:ss."""
    total = int(seconds)
    h, remainder = divmod(total, 3600)
    m, s = divmod(remainder, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _probe_video_streams(insv_path: Path) -> list[dict]:
    """Probe an .insv file and return its video stream metadata.

    Some ffprobe builds now and then lose the end of what they print while
    still exiting with status 0 (see `run_for_output`). A description cut
    short is not valid JSON, so ffprobe is run again when it does not parse,
    up to `_PROBE_ATTEMPTS` runs in all. ffprobe's `-o -`, which avoids the
    loss, needs release 5.1, and this command also works with older ones."""
    for _ in range(_PROBE_ATTEMPTS):
        result = run_for_output(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                "-select_streams",
                "v",
                str(insv_path),
            ]
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ffprobe failed (exit code {result.returncode}):\n{result.stderr}"
            )
        try:
            return json.loads(result.stdout)["streams"]
        except json.JSONDecodeError:
            continue
    raise RuntimeError(f"{insv_path}: ffprobe printed no readable description")


def _print_video_info(insv_path: Path, streams: list[dict]) -> None:
    """Print video metadata summary."""
    file_size = insv_path.stat().st_size
    click.echo(f"File size: {_format_file_size(file_size)}")
    click.echo(f"Video streams: {len(streams)}")
    for i, s in enumerate(streams):
        w = s.get("width", "?")
        h = s.get("height", "?")
        parts = [f"  Stream {i}: {w}x{h}"]
        r_frame_rate = s.get("r_frame_rate", "")
        if r_frame_rate and "/" in r_frame_rate:
            num, den = r_frame_rate.split("/")
            try:
                fps = int(num) / int(den)
                parts.append(f"{fps:.1f} fps")
            except ValueError, ZeroDivisionError:
                pass
        duration = s.get("duration")
        nb_frames = s.get("nb_frames")
        if duration:
            try:
                parts.append(_format_duration(float(duration)))
            except ValueError:
                pass
        if nb_frames:
            parts.append(f"{nb_frames} frames")
        click.echo(", ".join(parts))


def _run_ffmpeg(args: list[str], label: str) -> None:
    """Run ffmpeg, streaming stderr for progress. Raises on failure, and leaves
    no ffmpeg running when interrupted, so its output can be deleted."""
    click.echo(f"  {label}...")
    process = subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        last_line = ""
        for line in process.stderr:
            last_line = line
            # ffmpeg writes progress as carriage-return lines starting with "frame="
            stripped = line.strip()
            if stripped.startswith("frame="):
                click.echo(f"\r  {stripped}", nl=False)
        # Clear the progress line
        if last_line.strip().startswith("frame="):
            click.echo()
        returncode = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({label}, exit code {returncode})")


def _extract_dual_stream(
    insv_path: Path,
    sensor_dirs: list[Path],
) -> int:
    """Extract frames from a dual-stream .insv file (two separate video streams)."""
    for stream_idx, sensor_dir in enumerate(sensor_dirs):
        _run_ffmpeg(
            [
                "ffmpeg",
                "-i",
                str(insv_path),
                "-map",
                f"0:v:{stream_idx}",
                "-qscale:v",
                "2",
                _ffmpeg_frame_output(sensor_dir),
            ],
            label=f"Extracting stream {stream_idx} ({sensor_dir.name})",
        )

    left_frames = sorted(sensor_dirs[0].glob("frame_*.jpg"))
    right_frames = sorted(sensor_dirs[1].glob("frame_*.jpg"))
    if not left_frames:
        raise ValueError(f"No frames extracted from {insv_path}")
    if len(left_frames) != len(right_frames):
        raise ValueError(
            f"Stream frame count mismatch: {len(left_frames)} vs {len(right_frames)}"
        )
    return len(left_frames)


def _extract_side_by_side(
    insv_path: Path,
    sensor_dirs: list[Path],
) -> int:
    """Extract frames from a side-by-side .insv file (single 2:1 stream).

    The whole frames go to a temporary directory made for this run beside the
    sensor directories, on the disk the caller chose for the output, and
    removed at the end and on failure."""
    temp_dir = Path(
        tempfile.mkdtemp(prefix="_insv2rig_frames_", dir=sensor_dirs[0].parent)
    )

    try:
        _run_ffmpeg(
            [
                "ffmpeg",
                "-i",
                str(insv_path),
                "-qscale:v",
                "2",
                _ffmpeg_frame_output(temp_dir),
            ],
            label="Extracting frames",
        )

        frame_files = sorted(temp_dir.glob("frame_*.jpg"))
        if not frame_files:
            raise ValueError(f"No frames extracted from {insv_path}")

        try:
            w, h = image_dimensions(frame_files[0])
        except OSError as e:
            raise ValueError(f"Failed to read extracted frame: {frame_files[0]}") from e
        if w != 2 * h:
            raise ValueError(
                f"Expected 2:1 aspect ratio (dual fisheye side by side), "
                f"got {w}x{h}. This .insv file may be a single-lens capture "
                f"(e.g., Insta360 5.7K mode) which is not supported."
            )

        total = len(frame_files)
        click.echo(f"  Splitting {total} frames into left/right...")
        for i, frame_file in enumerate(frame_files):
            if (i + 1) % 100 == 0 or (i + 1) == total:
                click.echo(f"\r  Splitting frames: {i + 1}/{total}", nl=False)

            try:
                frame = read_image_rgb(frame_file)
            except OSError as e:
                raise ValueError(f"Failed to read extracted frame: {frame_file}") from e

            h, w = frame.shape[:2]
            mid = w // 2
            left = frame[:, :mid]
            right = frame[:, mid:]

            frame_name = frame_file.name
            write_image_rgb(sensor_dirs[0] / frame_name, left)
            write_image_rgb(sensor_dirs[1] / frame_name, right)
        click.echo()

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return len(frame_files)


def write_insv_camrig(
    camrig_path: Path,
    *,
    rig_name: str,
    sensor_names: list[str],
    frame_pattern: str,
    camera_model: str,
    camera_params: list[float],
    width: int,
    height: int,
    quaternions_wxyz,
    translations_xyz,
    baseline_m: float,
) -> None:
    """Write a back-to-back fisheye rig to a ``.camrig`` file.

    The two fisheye sensors share one calibrated camera, so the camera pool
    holds a single entry. ``quaternions_wxyz`` / ``translations_xyz`` are the
    canonical ``sensor_from_rig`` poses (WXYZ; the ``.camrig`` stores canonical
    sensor poses directly, D5) and are written verbatim — this function does no
    convention conversion. Each sensor's image pattern is
    ``<sensor>/<frame_pattern>``, relative to the directory holding the
    ``.camrig`` file (the rig root).
    """
    import numpy as np

    from ..camera.cameras import _CAMERA_PARAM_NAMES
    from .._sfmtool.geometry import CameraIntrinsics
    from .._sfmtool.fileio import write_camrig

    param_names = _CAMERA_PARAM_NAMES[camera_model]
    if len(camera_params) != len(param_names):
        raise ValueError(
            f"camera_params for {camera_model} expects {len(param_names)} "
            f"values, got {len(camera_params)}"
        )
    camera = CameraIntrinsics.from_dict(
        {
            "model": camera_model,
            "width": width,
            "height": height,
            "parameters": dict(zip(param_names, camera_params)),
        }
    ).to_dict()

    patterns = [f"{name}/{frame_pattern}" for name in sensor_names]
    write_camrig(
        path=str(camrig_path),
        name=rig_name,
        rig_type="fisheye_360",
        cameras=[camera],
        sensor_image_patterns=patterns,
        camera_indexes=[0] * len(sensor_names),
        quaternions_wxyz=np.asarray(quaternions_wxyz, dtype=np.float64),
        translations_xyz=np.asarray(translations_xyz, dtype=np.float64),
        rig_attributes={"baseline_m": baseline_m},
    )


def extract_insv_frames(
    insv_path: Path,
    output_dir: Path,
) -> tuple[int, list[str]]:
    """Extract dual-fisheye frames from an Insta360 .insv video file.

    Supports two .insv layouts:
    - **Dual-stream**: Two separate video streams (one per lens). Detected
      when ffprobe finds 2+ video streams.
    - **Side-by-side**: A single 2:1 video stream with both fisheye images
      concatenated horizontally.

    Args:
        insv_path: Path to the .insv video file.
        output_dir: Output directory. Fisheye images are written to
            output_dir/fisheye_left/ and output_dir/fisheye_right/. It may
            hold other files, but one of these two that is not empty, or the
            video's ``.camrig`` (`insv_camrig_path`), which the caller writes
            there next, raises ``ValueError`` before anything is written.

    Returns:
        Tuple of (num_frames, sensor_names).
    """
    insv_path = Path(insv_path)
    output_dir = Path(output_dir)

    sensor_names = _FISHEYE_SENSOR_NAMES
    require_no_rig_output(
        output_dir,
        sensor_names,
        insv_camrig_path(insv_path, output_dir).name,
        command="sfm insv2rig",
    )

    sensor_dirs = []
    for name in sensor_names:
        d = output_dir / name
        d.mkdir(parents=True, exist_ok=True)
        sensor_dirs.append(d)

    video_streams = _probe_video_streams(insv_path)
    _print_video_info(insv_path, video_streams)

    if len(video_streams) >= 2:
        num_frames = _extract_dual_stream(insv_path, sensor_dirs)
    elif len(video_streams) == 1:
        num_frames = _extract_side_by_side(insv_path, sensor_dirs)
    else:
        raise ValueError(f"No video streams found in {insv_path}")

    return num_frames, sensor_names
