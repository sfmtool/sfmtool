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
  reconstruction, by different rules. Both refuse one that several images
  match, but `--near-image` takes only an image name or the end of one.
  Confirmed by calling it with the names `images/left/f_1.jpg` and
  `images/right/f_1.jpg`: `images\right\f_1.jpg`, `./images/right/f_1.jpg`,
  `C:/ws/images/right/f_1.jpg` and a file number all match no image. The first
  is what tab completion gives in PowerShell. Its error for several images
  lists at most four of them. (`sfm flow` takes image files rather than image
  names, so its lookup, `_resolve_recon_image_index`, is a different one.)
- **Proposed fix:** Move `resolve_image_name` to a module both commands use,
  resolve `--near-image` with it, and give the accepted forms in one spec
  section that both command specs link.
- **Effort:** Small.
- **Risk:** Low.
