# Findings: fix-1226-02-motion-same-file-name

Findings made while making `sfm motion` analyze the images of each directory
as sequences of their own, on branch `fix-1226-02-motion-same-file-name`,
outside that change.

## Hygiene

**`sfm epipolar --pairs-dir` mixes the images of several directories**

- **Location:** [`src/sfmtool/_commands/epipolar.py`](../src/sfmtool/_commands/epipolar.py),
  the `if pairs_mode:` branch: `images_with_numbers` and `left_output`.
- **Problem:** The images are sorted by file number alone, whatever directory
  their names are in, and each picture is written to `<DIR>/<stem>.png`. For a
  reconstruction with `x/frame_01.jpg` and `y/frame_01.jpg`, such as one made
  from two videos or a rig like `kerry_park`, the pairs drawn join images of
  the two directories instead of the next frame of one, and the picture of
  `y/frame_01.jpg` replaces that of `x/frame_01.jpg` with no message. Read from
  the code; not confirmed by running.
- **Proposed fix:** Pair the images within each sequence that
  `sequences_of_names` in
  [`_sequences.py`](../src/sfmtool/_sequences.py) finds, and write each picture
  under its image's directory, or with the directory in the file name as
  `sfm heatmap` does.
- **Effort:** Small.
- **Risk:** Low. Which pairs are drawn, and the file names, change for a
  reconstruction of several directories.
