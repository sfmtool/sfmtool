# Findings: fix-1226-05-rig-outputs-keep-files

Findings made while making `sfm to-nerfstudio`, `sfm pano2rig` and `sfm
insv2rig` replace no existing file, on branch
`fix-1226-05-rig-outputs-keep-files`, outside that change.

## Hygiene

**`sfm extract-frames` writes to another directory when a path holds `%%`**

- **Location:** [`src/sfmtool/_video_frames.py`](../src/sfmtool/_video_frames.py),
  the `output` built from `frame_dir / FRAME_PATTERN` for an SDR video.
- **Problem:** ffmpeg reads the whole output path as a pattern, in which `%%`
  stands for `%`. The frames of `a%%b.mp4` therefore go to `<DIR>/a%b/`, a
  directory the command did not check. Confirmed by a run with an existing
  `a%b/frame_000001.jpg`: it was replaced, and the command then stopped with
  "ffmpeg reported 2 frames of … which does not match the frame files". From
  running ffmpeg alone, a directory `50%` gives one file named
  `frame_%06d.jpg` and an error, and `c%02d` an error that `c01/` does not
  exist.
- **Proposed fix:** Double each `%` of the directory in the path given to
  ffmpeg, as `_ffmpeg_frame_output` in
  [`insv2rig.py`](../src/sfmtool/rig/insv2rig.py) does, with one function for
  both.
- **Effort:** Small.
- **Risk:** Low. Only a path with a `%` changes.

**`sfm insv2rig` stops on some paths outside ASCII on Windows**

- **Location:** [`src/sfmtool/rig/insv2rig.py`](../src/sfmtool/rig/insv2rig.py),
  the ffprobe call and `_run_ffmpeg`.
- **Problem:** Both calls read the program's output as text with no encoding
  given. ffmpeg prints paths in UTF-8, so when Python is not in UTF-8 mode the
  output is decoded as the system's code page. Confirmed with `PYTHONUTF8=0`: a
  video named `日本Á.insv` stops with `'charmap' codec can't decode byte 0x81`.
  No file is replaced; empty sensor directories are left.
- **Proposed fix:** Pass `encoding="utf-8", errors="replace"` to both calls, as
  `src/sfmtool/_video_frames.py` does.
- **Effort:** Small.
- **Risk:** Low.

**An output directory below a file gives a traceback or a bare system error on Windows**

- **Location:** [`src/sfmtool/_output_directory.py`](../src/sfmtool/_output_directory.py),
  `_held_names`, and the commands that call it.
- **Problem:** For an output `file.txt/out`, Windows reports the path as missing,
  so the check accepts it and creating the directory fails. `sfm to-nerfstudio`,
  `sfm web-export`, `sfm extract-frames` and `sfm pick-images --new-workspace`
  then end in a traceback, and `sfm pano2rig` prints `[WinError 183]`. Nothing
  is written. Confirmed by runs on Windows.
- **Proposed fix:** In `_held_names`, when the path is missing, look for its
  nearest parent that exists and raise `NotADirectoryError` when that is not a
  directory.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-26): **Done** — `_held_names` raises for a path below a file
> on every system, so each command that uses the checks refuses it with a
> message before any work, and `sfm to-colmap-db` does so for its output file.
> Branch `fix-1226-08-colmap-database-kept`._
