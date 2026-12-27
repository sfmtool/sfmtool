# Findings: fix-1226-15-image-outputs-checked-first

Findings made while making the commands that write an image to a given path
refuse an extension that is not written before their work, on branch
`fix-1226-15-image-outputs-checked-first`, outside that change.

## Hygiene

**A `--json` path that is a directory the same run makes fails after the work**

- **Location:** `motion` in
  [`src/sfmtool/_commands/motion.py`](../src/sfmtool/_commands/motion.py)
  (`--json` with `--save-flow-dir`) and `_pick_from_videos` in
  [`src/sfmtool/_commands/pick_images.py`](../src/sfmtool/_commands/pick_images.py)
  (`--json` with `--new-workspace`).
- **Problem:** `sfm motion ... --save-flow-dir new/x --json new` with `new`
  missing passes the check of each path, then makes `new` a directory and ends
  with "Failed to write JSON report" after the analysis, which a run confirmed.
  `sfm pick-images --new-workspace DIR --json DIR` reads the same in the code;
  not confirmed by running.
- **Proposed fix:** Refuse a `--json` path that is the run's output directory or
  a parent of it, with one check beside `output_file_problem` in
  [`src/sfmtool/_output_directory.py`](../src/sfmtool/_output_directory.py).
- **Effort:** Small.
- **Risk:** Low.

**An image too large for the format its path names is refused only after the work**

- **Location:** `panorama` in
  [`src/sfmtool/_commands/panorama.py`](../src/sfmtool/_commands/panorama.py).
- **Problem:** The size of the panorama is known from `--equirect-width` before
  the work, but a format's limit on a side is met only by the encoder:
  `sfm panorama -o pano.ico --equirect-width 1024` renders the image and then
  fails, since an ICO side is at most 256 pixels, which a run confirmed. A WebP
  side is at most 16384 pixels and a JPEG side 65535, by the tests of
  `write_image_rgb`. The montages of `inspect --strips` and `compare --strips`
  have the same limits, but their size is known only when they are made.
- **Proposed fix:** Let the encoder say whether it takes a size in a format, and
  ask it in `sfm panorama` before the render.
- **Effort:** Small.
- **Risk:** Low.
