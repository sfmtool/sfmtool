# Findings: fix-1226-14-epipolar-image-by-name

Findings made while making `sfm epipolar` refuse a file name that several
images have, on branch `fix-1226-14-epipolar-image-by-name`, outside that
change.

## Hygiene

**`sfm panorama --near-image` refuses paths and file numbers that `sfm epipolar` accepts**

- **Location:** `_resolve_reference_index` in
  [`src/sfmtool/rig/panorama.py`](../src/sfmtool/rig/panorama.py), and
  `resolve_image_name` in
  [`src/sfmtool/_commands/epipolar.py`](../src/sfmtool/_commands/epipolar.py).
- **Problem:** Two functions each resolve an argument that names one image of a
  reconstruction, by different rules. Both refuse one that several images match,
  but `--near-image` takes only an image name or the end of one. Confirmed by
  calling it with the names `images/left/f_1.jpg` and `images/right/f_1.jpg`:
  `images\right\f_1.jpg`, `./images/right/f_1.jpg`, `C:/ws/images/right/f_1.jpg`
  and a file number all match no image. Tab completion in PowerShell gives
  `.\images\right\f_1.jpg`, which matches none either. Its error for several
  images lists at most four of them. (`sfm flow` takes image files rather than
  image names, so its lookup, `_resolve_recon_image_index`, is a different one.)
- **Proposed fix:** Move `resolve_image_name` to a module both commands use,
  resolve `--near-image` with it, and give the accepted forms in one spec
  section that both command specs link.
- **Effort:** Small.
- **Risk:** Low.

**`sfm flow --reconstruction` compares an image outside the workspace with one from another directory**

- **Location:** `_resolve_recon_image_index` in
  [`src/sfmtool/visualization/_flow_display.py`](../src/sfmtool/visualization/_flow_display.py).
- **Problem:** An image file outside the reconstruction's workspace is looked up
  by its file name alone, so its directory is ignored. Confirmed by calling it
  with the one image name `walk1/frame_01.jpg` and the file
  `<elsewhere>/walk2/frame_01.jpg`: it returns `walk1/frame_01.jpg`. The flow of
  one photograph is then compared with the correspondences of another. An image
  file inside the workspace is refused unless it is an image of the
  reconstruction.
- **Proposed fix:** Decide whether a copy in a directory of another name, such
  as `copy/b.jpg` for `images/b.jpg`, which
  `test_outside_workspace_unique_file_name` expects to work, should still be
  found. If not, require the path to end with the whole image name, as
  `sfm epipolar` does. If so, print the image name it was matched with.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-27): **Done** — by the maintainer's decision, `sfm flow`
> requires its images to be inside the workspace. With `--reconstruction` an
> image outside the reconstruction's workspace is refused, and the lookup by
> file name alone is removed; without it, both images must be in one workspace.
> Branch `fix-1226-17-flow-images-in-workspace`._
