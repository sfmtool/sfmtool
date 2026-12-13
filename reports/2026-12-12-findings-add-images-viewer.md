# Findings: add-images-viewer

Findings found while making the change on the branch `add-images-viewer`
(the viewer's *Add Images...* entry and dialog, and the MCP tools
`add_camera_images` and `list_camera_image_candidates`).

## Hygiene

**The rule for which files are photographs is written out in eight places**

- **Location:** `SIFT_IMAGE_EXTENSIONS` in
  [`src/sfmtool/_filenames.py`](../src/sfmtool/_filenames.py), and the
  module-level copies in
  [`_commands/solve.py`](../src/sfmtool/_commands/solve.py),
  [`_commands/pick_images.py`](../src/sfmtool/_commands/pick_images.py),
  [`_commands/estimate_intrinsics.py`](../src/sfmtool/_commands/estimate_intrinsics.py)
  and [`camrig/from_rig_config.py`](../src/sfmtool/camrig/from_rig_config.py)
  (`.png`, `.jpg`, `.jpeg`), the wider ones in
  [`_commands/motion.py`](../src/sfmtool/_commands/motion.py),
  [`camrig/create.py`](../src/sfmtool/camrig/create.py) and
  [`_video_frames.py`](../src/sfmtool/_video_frames.py) (adding `.tif`,
  `.tiff`, `.bmp`), and now `add_images::IMAGE_EXTENSIONS` in
  [`crates/sfm-explorer/src/add_images.rs`](../crates/sfm-explorer/src/add_images.rs),
  which copies `SIFT_IMAGE_EXTENSIONS` because no Rust crate states the rule.
- **Problem:** Which files of a directory are a workspace's photographs is one
  rule, held as eight literal tuples in two languages, three of them with a
  different set. A change to it (another extension, say) has to find every
  copy, and the viewer's dialog and `sfm sift` can come to disagree about which
  files a directory holds. Breaks "logic lives in Rust"
  ([STANDARDS.md](../specs/STANDARDS.md)) for a rule the viewer now needs too.
- **Proposed fix:** State the rule once in Rust, beside the image name rules
  in `sfmtool-archive-io` or in `sfmtool_core::workspace`, bind it, and have
  the Python modules and the viewer read it; decide whether the wider set of
  `motion` and `camrig create` is a second rule or the same one.
- **Effort:** Small to medium.
- **Risk:** Low; a command that lists `.tif` today would stop if the narrower
  set were taken for it.
