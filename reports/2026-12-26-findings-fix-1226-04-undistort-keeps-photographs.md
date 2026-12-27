# Findings: fix-1226-04-undistort-keeps-photographs

Findings made while making `sfm undistort` write only to a new or empty output
directory, on branch `fix-1226-04-undistort-keeps-photographs`, outside that
change. They come from reading the commands that write several files into a
directory they are given, and each was confirmed by a run on a copy whose files
were compared by checksum before and after.

`sfm extract-frames`, `sfm web-export` and `sfm pick-images --new-workspace`
already refuse an output directory that is not empty, the second unless
`--overwrite` is given.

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
  attempt stops at a missing image. The lost file is an undistorted copy, which
  can be made again, unless the reconstruction's own cameras were already
  pinhole, when it is an original. In a directory that is not the workspace,
  unrelated files at `images/<name>`, `images_2/<name>` and `transforms.json`
  are replaced with no message.
- **Proposed fix:** Refuse an output directory that is not empty, before
  anything is written, as `sfm undistort` does, with one function for both.
- **Effort:** Small.
- **Risk:** Low. Exporting again to the same directory then needs it deleted
  first.

> _Status (2026-12-26): **Done** — `sfm to-nerfstudio` writes only to an output
> directory that is new or empty and refuses any other before writing, by the
> function `sfm undistort` uses. Two images with one file name are refused
> before anything is written too. Branch
> `fix-1226-05-rig-outputs-keep-files`._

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

> _Status (2026-12-26): **Done** — a face directory that is not empty, or an
> existing `cubemap.camrig`, is refused before anything is written, with a list
> of everything in the way. Branch
> `fix-1226-05-rig-outputs-keep-files`._

**`sfm insv2rig` replaces another video's frames and deletes a `_temp_frames` directory**

- **Location:** [`src/sfmtool/rig/insv2rig.py`](../src/sfmtool/rig/insv2rig.py),
  `extract_insv_frames`, `_extract_dual_stream` and `_extract_side_by_side`.
- **Problem:** Frames are written to `<OUTPUT>/fisheye_left/frame_000001.jpg`
  and on, whatever is there. A run on a side-by-side video replaced an existing
  `fisheye_left/frame_000001.jpg` with no message, as a second video extracted
  into one directory does to the first. The same layout extracts through
  `<OUTPUT>/_temp_frames` and deletes that directory at the end, with a file
  that was in it before the run. The dual-stream layout replaces
  `fisheye_left/frame_000001.jpg` too, confirmed by a run. A `frame_*.jpg` left
  in `_temp_frames` is also read as a frame of the video.
- **Proposed fix:** Refuse, before anything is written, when a sensor directory
  exists and is not empty, and extract through a directory made by
  `tempfile.mkdtemp` inside the output.
- **Effort:** Small.
- **Risk:** Low. A second extraction into one directory is refused.

> _Status (2026-12-26): **Done** — a sensor directory that is not empty, or an
> existing `.camrig` of the video's name, is refused before anything is written,
> and a side-by-side video is extracted through a temporary directory of the
> run's own. A `%%` in the output path no longer makes ffmpeg write to another
> directory. Branch
> `fix-1226-05-rig-outputs-keep-files`._

**`sfm epipolar --pairs-dir` can write its pictures over PNG photographs**

- **Location:** [`src/sfmtool/_commands/epipolar.py`](../src/sfmtool/_commands/epipolar.py),
  the `if pairs_mode:` branch, `left_output` and `right_output`.
- **Problem:** Each picture is written to `<DIR>/<stem>.png`, which is the
  photograph itself when the photographs are PNG files and `DIR` is their
  directory. Confirmed on a reconstruction of 17 PNG images: all 17 were
  replaced by drawings and the command exited normally. That two images of one
  name share a picture was a separate finding, resolved on the same branch as
  this one.
- **Proposed fix:** End the picture's name in `_epipolar.png`, and refuse a
  picture path that is one of the reconstruction's images.
- **Effort:** Small.
- **Risk:** Low. The file names change.

> _Status (2026-12-26): **Done** — `--pairs-dir` writes only to a directory that
> is new or empty and refuses any other before writing, by the function `sfm
> undistort` uses, so the pictures keep their names. In single pair mode, a file
> at the `_other` path, which the command line does not name, is no longer
> replaced. Branch `fix-1226-06-epipolar-pairs-dir`._

**`sfm to-colmap-db` from a `.matches` file and `sfm solve --colmap-dir` delete a `database.db`**

- **Location:** [`src/sfmtool/_commands/to_colmap_db.py`](../src/sfmtool/_commands/to_colmap_db.py),
  `_from_matches`, and
  [`src/sfmtool/colmap/db_setup.py`](../src/sfmtool/colmap/db_setup.py),
  `_setup_for_sfm_from_matches`.
- **Problem:** The database is built as `database.db` in the output's
  directory, after deleting a file of that name, and then moved to the name
  that was asked for. `sfm to-colmap-db m.matches d/other.db` deleted an
  existing `d/database.db`, which the command line does not name, with no
  message. `sfm solve -i --colmap-dir D` deletes an existing `D/database.db` in
  the same way, in `_setup_for_sfm` and `_setup_for_sfm_from_matches`.
- **Proposed fix:** Build the database in a temporary directory beside the
  output, or pass the output's path to `_setup_for_sfm_from_matches`. Refuse a
  `--colmap-dir` that already holds a `database.db`.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-26): **Done** — `sfm to-colmap-db` builds the database in a
> temporary directory beside its output and moves it there when it is complete,
> from a `.sfmr` as from a `.matches` file, so it changes no other file and a
> failure leaves an existing output as it was. It refuses an output beside which
> SQLite's `-wal`, `-shm` or `-journal` file of that name exists. `sfm solve
> --colmap-dir` writes only to a directory that is new or empty and refuses any
> other before any work. Branch `fix-1226-08-colmap-database-kept`._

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

> _Status (2026-12-26): **Done** — `sfm align` refuses an output directory that
> holds a file of any name it would write, and `sfm to-colmap-bin` one that holds
> a `.bin` or `.txt` file of a COLMAP model, each before it reads its input and
> with a list of what is in the way. There is no `--overwrite` flag. Branch
> `fix-1226-09-outputs-not-replaced`._

**An undistorted workspace inside its source workspace is searched for photographs**

- **Location:** `expand_paths` in
  [`src/sfmtool/_filenames.py`](../src/sfmtool/_filenames.py), and the default
  output directory in
  [`src/sfmtool/_commands/undistort.py`](../src/sfmtool/_commands/undistort.py).
- **Problem:** The default output, `<stem>_undistorted/` beside the input, is
  inside the source workspace, and a search of a directory that holds it takes
  the undistorted images as photographs of the source. A workspace of 17 images
  that held two outputs gave 51 images. `sfm sift --extract` on a directory
  with an output inside it wrote `.sift` files into the output.
- **Proposed fix:** Leave out of a search every directory below the searched one
  that holds its own `.sfm-workspace.json`, and print how many images that left
  out.
- **Effort:** Medium.
- **Risk:** Medium. A person who keeps workspaces inside each other on purpose
  would have to name the inner one.
