# Findings: fix-1220-55-solve-image-twice

Findings made while making the commands keep an image that their paths name
twice once, on branch `fix-1220-55-solve-image-twice`, outside that change.
Both are about two different images that have the same file name in different
directories.

## Hygiene

**`sfm motion` leaves out images whose file name another directory also has**

- **Location:** [`src/sfmtool/_commands/motion.py`](../src/sfmtool/_commands/motion.py),
  the image-sequence mode: `summarize_paths_by_sequence(filenames)` and
  `name_to_path`.
- **Problem:** The sequences are detected from the file names without their
  directories, and `name_to_path` keeps one path per file name. With
  `x/frame_01.jpg` to `x/frame_03.jpg` and the same three names in `y/`, `sfm
  motion` on their parent prints `Found 6 images in 1 sequence(s)`, analyzes
  one sequence of 3 frames and says nothing about the other three images.
  Confirmed by running it. This is the layout `sfm extract-frames` writes for
  two videos. When the two directories hold different frame numbers, the code
  puts them in one sequence, so flow would be measured between frames of two
  videos; that case was read from the code and not run. `sfm solve
  --seq-overlap` groups by directory first, with `group_by_directory`.
- **Proposed fix:** Group the images with `group_by_directory` and detect the
  sequences of each directory on its own, naming each by its directory in the
  printed lines and the JSON report, and update
  [`motion-command.md`](../specs/cli/reconstruction/motion-command.md).
- **Effort:** Small to medium.
- **Risk:** Low. The sequence names in the printed output and the JSON report
  change when there are several directories.

> _Status (2026-12-26): **Done** — `sfm motion` detects the sequences of each
> directory on its own, names each by its directory in the printed lines, the
> JSON report and the `--save-flow-dir` files, and names the images that are in
> no sequence, for images and for a reconstruction; `sfm motion` and `sfm solve
> --seq-overlap` share the detection in `_sequences.py`; branch
> `fix-1226-02-motion-same-file-name`._

**`sfm sift --draw` writes images of the same file name over each other**

- **Location:** [`src/sfmtool/_commands/sift.py`](../src/sfmtool/_commands/sift.py),
  `output_path = draw_output_dir / image_basename`.
- **Problem:** Each drawing is written to `<DIR>/<name>`, whatever directory
  its image is in, so a later image replaces the drawing of an earlier one of
  the same name with no message. Confirmed by running it on `x/frame_01.jpg`
  to `x/frame_03.jpg` and the same names in `y/`: six images are read and three
  files are left.
- **Proposed fix:** Write each drawing under its image's directory relative to
  the deepest directory that holds all the images, or refuse two images with
  the same file name before drawing any.
- **Effort:** Small.
- **Risk:** Low.
