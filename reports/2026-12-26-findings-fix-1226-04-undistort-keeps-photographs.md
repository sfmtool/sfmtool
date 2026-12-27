# Findings: fix-1226-04-undistort-keeps-photographs

Findings made while making `sfm undistort` write only to a new or empty output
directory, on branch `fix-1226-04-undistort-keeps-photographs`, outside that
change. They come from reading the commands that write several files into a
directory they are given, and each was confirmed by a run on a copy whose files
were compared by checksum before and after.

`sfm extract-frames` and `sfm web-export` already refuse an output directory
that is not empty, the second unless `--overwrite` is given.

## Hygiene

**`sfm to-nerfstudio` deletes the photographs when its output is the reconstruction's workspace**

- **Location:** [`src/sfmtool/_to_nerfstudio.py`](../src/sfmtool/_to_nerfstudio.py),
  `_place_one_image` and `export_to_nerfstudio`.
- **Problem:** Each image is copied to `<OUTPUT_DIR>/images/<file name>`, and
  `_place_one_image` deletes a file already there before it copies. When the
  output directory is the workspace and its photographs are in `images/`, that
  file is the source: it is deleted and the copy fails. Confirmed on an
  undistorted workspace, the usual input: `sfm to-nerfstudio
  pin/sfmr/undistorted.sfmr pin` stops with `[WinError 2] The system cannot
  find the file specified`, and the first photograph is gone. Each further
  attempt stops at a missing image. In a directory that is not the workspace,
  unrelated files at `images/<name>`, `images_2/<name>` and `transforms.json`
  are replaced with no message.
- **Proposed fix:** Refuse an output directory that is not empty, before
  anything is written, as `sfm undistort` does, with one function for both.
- **Effort:** Small.
- **Risk:** Low. Exporting again to the same directory then needs it deleted
  first.

**`sfm pano2rig` can write the face images over the panoramas**

- **Location:** [`src/sfmtool/rig/pano2rig.py`](../src/sfmtool/rig/pano2rig.py),
  `convert_panoramas` and `write_pano_camrig`.
- **Problem:** The faces are written to `<OUTPUT>/<face>/frame_000000.jpg` and
  on, whatever is there. With three panoramas `front/frame_000000.jpg` to
  `front/frame_000002.jpg`, `sfm pano2rig ws/front -o ws` replaced all three
  with their front faces and exited normally. The faces and the
  `cubemap.camrig` of another capture converted into the same directory are
  replaced too, and its frames past the new count stay beside the new ones,
  where the `.camrig` pattern matches them.
- **Proposed fix:** Refuse, before anything is written, when `cubemap.camrig`
  exists or a face directory exists and is not empty. The output directory
  itself is often a workspace root, so it need not be empty.
- **Effort:** Small.
- **Risk:** Low. A second conversion into one directory is refused.

**`sfm insv2rig` replaces another video's frames and deletes a `_temp_frames` directory**

- **Location:** [`src/sfmtool/rig/insv2rig.py`](../src/sfmtool/rig/insv2rig.py),
  `extract_insv_frames`, `_extract_dual_stream` and `_extract_side_by_side`.
- **Problem:** Frames are written to `<OUTPUT>/fisheye_left/frame_000001.jpg`
  and on, whatever is there. A run on a side-by-side video replaced an existing
  `fisheye_left/frame_000001.jpg` with no message, as a second video extracted
  into one directory does to the first. The same layout extracts through
  `<OUTPUT>/_temp_frames` and deletes that directory at the end, with a file
  that was in it before the run. The dual-stream layout writes to the same
  names; that was read from the code, not run.
- **Proposed fix:** Refuse, before anything is written, when a sensor directory
  exists and is not empty, and extract through a directory made by
  `tempfile.mkdtemp` inside the output.
- **Effort:** Small.
- **Risk:** Low. A second extraction into one directory is refused.

**`sfm epipolar --pairs-dir` can write its pictures over PNG photographs**

- **Location:** [`src/sfmtool/_commands/epipolar.py`](../src/sfmtool/_commands/epipolar.py),
  the `if pairs_mode:` branch, `left_output` and `right_output`.
- **Problem:** Each picture is written to `<DIR>/<stem>.png`, which is the
  photograph itself when the photographs are PNG files and `DIR` is their
  directory. Confirmed on a reconstruction of 17 PNG images: all 17 were
  replaced by drawings and the command exited normally. That two images of one
  name share a picture is a separate finding, in
  [2026-12-26-findings-fix-1226-02-motion-same-file-name.md](2026-12-26-findings-fix-1226-02-motion-same-file-name.md).
- **Proposed fix:** End the picture's name in `_epipolar.png`, and refuse a
  picture path that is one of the reconstruction's images.
- **Effort:** Small.
- **Risk:** Low. The file names change.

**`sfm to-colmap-db` from a `.matches` file deletes a `database.db` beside its output**

- **Location:** [`src/sfmtool/_commands/to_colmap_db.py`](../src/sfmtool/_commands/to_colmap_db.py),
  `_from_matches`, and
  [`src/sfmtool/colmap/db_setup.py`](../src/sfmtool/colmap/db_setup.py),
  `_setup_for_sfm_from_matches`.
- **Problem:** The database is built as `database.db` in the output's
  directory, after deleting a file of that name, and then moved to the name
  that was asked for. `sfm to-colmap-db m.matches d/other.db` deleted an
  existing `d/database.db`, which the command line does not name, with no
  message.
- **Proposed fix:** Build the database in a temporary directory beside the
  output, or pass the output's path to `_setup_for_sfm_from_matches`.
- **Effort:** Small.
- **Risk:** Low.

**`sfm align` and `sfm to-colmap-bin` replace files already in their output directory**

- **Location:** [`src/sfmtool/align/multi.py`](../src/sfmtool/align/multi.py),
  `align_command`, and
  [`src/sfmtool/colmap/io.py`](../src/sfmtool/colmap/io.py),
  `save_colmap_binary`.
- **Problem:** `sfm align` refuses an output directory that holds an input, but
  replaces any other `.sfmr` there that has an input's file name. `sfm
  to-colmap-bin` replaces the `cameras.bin`, `images.bin`, `points3D.bin`,
  `rigs.bin` and `frames.bin` of a model already in its directory, such as the
  one a reconstruction was imported from. Neither prints anything about it.
- **Proposed fix:** Refuse when a file that would be written exists, naming it.
- **Effort:** Small.
- **Risk:** Medium. A script that exports again to one directory would have to
  delete it first, so a maintainer may prefer an `--overwrite` flag.
