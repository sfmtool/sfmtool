# Findings: fix-1226-06-epipolar-pairs-dir

Findings made while making `sfm epipolar` replace no file it was not told to,
on branch `fix-1226-06-epipolar-pairs-dir`, outside that change.

## Hygiene

**The pictures of `sfm epipolar --pairs-dir` in a workspace are searched as photographs**

> _Status (2026-12-27): **Done** — a command that fills a directory with
> pictures puts a file `.sfm-not-photographs` in it, and the searches for
> photographs leave the directory out and print how many images that is
> ([workspace.md § Directories a search leaves out](../specs/workspace/workspace.md#directories-a-search-leaves-out)).
> `sfm epipolar --pairs-dir`, `sfm heatmap`, `sfm render-patches`, `sfm sift
> --draw`, `sfm motion --save-flow-dir` and `sfm to-nerfstudio` do, branch
> `fix-1226-13-nested-workspaces`._

- **Location:** `pairs_dir` in
  [`src/sfmtool/_commands/epipolar.py`](../src/sfmtool/_commands/epipolar.py),
  and `expand_paths` in
  [`src/sfmtool/_filenames.py`](../src/sfmtool/_filenames.py).
- **Problem:** A picture is named as its photograph with `.png`, so a later
  search of a directory that holds the pictures takes them as images. Confirmed
  in a workspace of 17 images with a `--pairs-dir viz` inside it: `sfm sift
  --extract .` expanded to 34 images. `sfm heatmap` and `sfm render-patches`
  also write PNG files to a directory they are given, not confirmed by running.
  The drawings of `sfm sift --draw` have a name searches can leave out, and
  their open finding is in
  `2026-12-26-findings-fix-1226-03-sift-draw-same-file-name.md`;
  these pictures have none.
- **Proposed fix:** Decide with that finding on one mark for every directory or
  file of drawings, and leave them out of the searches with a printed count.
- **Effort:** Medium.
- **Risk:** Low.

> _Status (2026-12-27): **Needs decision** — which mark, or which name, tells a directory of drawings, so that searches leave them out._

**`sfm epipolar` takes the first of several images with the file name it is given**

- **Location:** `_find_image_index` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py).
- **Problem:** A file name without its directory that several images have gives
  the first of them with no message, while a file number that several images
  have is an error listing them. Confirmed on a reconstruction with
  `walk1/frame_01.jpg` and `walk2/frame_01.jpg`: `sfm epipolar two.sfmr
  frame_01.jpg walk2/frame_02.jpg --draw e.png` exits normally and prints only
  `Image 1: frame_01.jpg`, so nothing says which image was drawn.
- **Proposed fix:** Raise the error that lists the images, as
  `resolve_image_name` does for a number, and print the whole image names.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-27): **Done** — `resolve_image_name` resolves every form of an
> image argument (whole image name, file number, path on disk, path that ends
> with an image name, end of an image name) and stops with an error that lists
> the images when several match. A directory that is not the image's matches
> nothing, where it was ignored before;
> `_find_image_index` is gone, and the command prints whole image names. The
> list of similar names for an argument that matches nothing no longer repeats
> the first of several images with one file name. Branch
> `fix-1226-14-epipolar-image-by-name`._

**`sfm epipolar --undistort` fails on every pair**

- **Location:** `_draw_undistorted` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py).
- **Problem:** The points that pycolmap's `cam_from_img` returns have two
  components and are passed to `img_from_cam`, which takes three, so it raises
  `TypeError` (pycolmap 4.2.1). Confirmed on the 17-image bull workspace, for a
  single pair and with `--pairs-dir`, which draws 0 of 17. The one test that
  names the option checks only that it excludes `--rectify`. The spec, and the
  error that `--rectify` gives for a fisheye camera, both recommend
  `--undistort`.
- **Proposed fix:** Append 1 to each point before `img_from_cam`, and test a
  real `--undistort` drawing.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-26): **Done** — `--undistort` makes its pictures and places
> its points with sfmtool's own cameras instead of pycolmap's, so it draws every
> camera model but a panorama, the spline models and the per-image adjustments
> included, and leaves out features outside the undistorted pictures. Its tests
> measure the drawn points and lines. Branch `fix-1226-07-epipolar-undistort`._
