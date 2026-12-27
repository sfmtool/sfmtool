# Findings: fix-1226-10-solve-output-checked-first

Findings made while making the commands that write after long work refuse an
output path that cannot be written before that work, on branch
`fix-1226-10-solve-output-checked-first`, outside that change.

## Hygiene

**Five outputs in a missing directory fail after the work, where the other commands make the directory**

- **Location:** `assemble_montage` and `assemble_point_strips` in
  [`src/sfmtool/strips/_montage.py`](../src/sfmtool/strips/_montage.py)
  (`sfm inspect --strips -o` and `sfm compare --strips`), `write_report` in
  [`src/sfmtool/motion/report.py`](../src/sfmtool/motion/report.py)
  (`sfm motion --json`), `_run` in
  [`src/sfmtool/_commands/pick_images.py`](../src/sfmtool/_commands/pick_images.py)
  (`--json`), and `_save_flow_color_image` in
  [`src/sfmtool/visualization/_flow_display.py`](../src/sfmtool/visualization/_flow_display.py)
  (`sfm flow --draw`).
- **Problem:** Each writes without making the parent directories of its path, so
  `new/out.png` fails when `new` is missing, after all the work. The `.sfmr` and
  `.matches` writers, `sfm panorama`, `sfm epipolar --draw` and
  `sfm estimate-intrinsics --write-camrig` make them. All five were confirmed by
  runs on the `seoul_bull_sculpture` images: `sfm pick-images --json` ends with a
  Python traceback after it has written the named image list, and the others
  print an error.
  `sfm flow --draw` also finds a path below a file only then, which the same
  runs confirmed. It has no `OutputFile` type, because it writes the path itself
  only with `--side-by-side`, so a directory there is no problem without it.
- **Proposed fix:** Make the parent directories before each write, as
  `sfm panorama` does, and turn an `OSError` of `sfm pick-images --json` into a
  `click.ClickException`.
- **Effort:** Small.
- **Risk:** Low.

**An output image whose extension names no format is refused only after the work**

- **Location:** `sfm panorama --output`, `sfm inspect --strips --output`,
  `sfm compare --strips` and `sfm flow --draw`, which all write with
  `write_image_rgb`.
- **Problem:** `-o pano.xyz`, or `-o pano` with no extension, fails when the
  image is encoded, after it was rendered. Confirmed by runs of `sfm panorama`
  with both paths and of `sfm inspect --strips` with the first; the other two
  call the same writer and were not run. A large panorama of many images is the
  costly case.
- **Proposed fix:** Refuse the extension while the command line is read, with a
  check that asks the Rust encoder which formats it writes, so that no list of
  extensions is repeated in Python.
- **Effort:** Small. It needs a new binding.
- **Risk:** Low.
