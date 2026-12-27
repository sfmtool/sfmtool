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
