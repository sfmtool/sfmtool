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

> _Status (2026-12-19): **Partially done** — the rules are stated once, in
> `sfmtool_core::workspace::photograph_files`, as two named constants:
> `PHOTOGRAPH_EXTENSIONS` (`.png`, `.jpg`, `.jpeg`) and
> `IMAGE_FILE_EXTENSIONS` (those and `.tif`, `.tiff`, `.bmp`), with
> `is_photograph_file_name` for the viewer. They are bound as
> `sfmtool.workspace.PHOTOGRAPH_EXTENSIONS` and `IMAGE_FILE_EXTENSIONS`, and
> every copy (the eight named here and those in `_commands/match.py`,
> `_commands/inspect.py` and `rig/pano2rig.py`) now reads them, the viewer's
> *Add Images...* included. No command lists different files. A test fails on
> a new copy in `src/sfmtool` or `crates`. Branch
> `fix-1219-15-photograph-extensions`._
>
> _Status (2026-12-19): **Needs decision** — whether to make the two rules
> one. The Rust image readers decode TIFF and BMP as well (the `image` crate
> with its default features), and `sfm sift` is already handed a `.tif` named
> directly on the command line, since `expand_paths` keeps a named file
> whatever its extension (whether its OpenCV and COLMAP backends read one is
> not confirmed by running).
> Unifying would make `sfm sift`, `match`, `solve`, `pick-images`,
> `estimate-intrinsics`, `ws mipmaps`, `camrig cp` and `inspect`, and the
> viewer's *Add Images...*, take `.tif`, `.tiff` and `.bmp` files from a
> directory or a named image list. A `.camrig` that `sfm camrig create` writes
> for `.tif` sensor images is solved only when the images are named one by
> one, since `sfm solve`'s directory expansion skips them (not confirmed by
> running). Keeping two rules keeps today's behaviour, now documented in
> `specs/workspace/workspace.md` § "Which files are photographs". Branch
> `fix-1219-15-photograph-extensions`._
>
> _Status (2026-12-20): **Done** — the two lists are merged into one rule,
> `PHOTOGRAPH_EXTENSIONS` (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`)
> in `sfmtool_core::workspace::photograph_files`, bound as
> `sfmtool.workspace.PHOTOGRAPH_EXTENSIONS`; `IMAGE_FILE_EXTENSIONS` is gone.
> `sfm sift`, `match`, `solve`, `pick-images`, `estimate-intrinsics`,
> `ws mipmaps`, `camrig cp` and `inspect`, and the viewer's *Add Images...*,
> now take `.tif`, `.tiff` and `.bmp` files from a directory or a named image
> list; `motion`, `camrig create`, `pano2rig` and the video refusal of
> `extract-frames` and `pick-images` take the same six as before. Checked by
> running `sfm sift --extract` with the `sfmtool`, `opencv` and `colmap`
> backends, `sfm solve`, `sfm match`, `sfm motion`, `sfm pick-images`,
> `sfm ws mipmaps` and `sfm inspect` on TIFF and BMP copies of
> seoul_bull_sculpture. Branch `fix-1219-15-photograph-extensions`._
