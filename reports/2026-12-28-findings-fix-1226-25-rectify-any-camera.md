# Findings: fix-1226-25-rectify-any-camera

Findings made while making `sfm epipolar --rectify` draw the pictures of every
perspective camera, on branch `fix-1226-25-rectify-any-camera`, outside that
change.

## Hygiene

**`sfm epipolar --rectify` ignores `--line-thickness`**

- **Location:** `_draw_rectified` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py).
- **Problem:** The function takes no thickness and draws every line 1 pixel
  wide. The other two modes use the option, and
  [epipolar-command.md](../specs/cli/visualization/epipolar-command.md#options)
  states no exception. Found by reading the code.
- **Proposed fix:** Pass `line_thickness` on and draw the lines with it.
- **Effort:** Small.
- **Risk:** Low.

**`sfm epipolar` can name the wrong sweep**

- **Location:** `_sweep_matches` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py),
  and `check_rectification_safe` in
  [`src/sfmtool/feature_match/_geometry.py`](../src/sfmtool/feature_match/_geometry.py).
- **Problem:** With `--sweep-with-max-features` the command prints "rectified
  sweep" or "polar sweep" from a Python check of the epipole in image 2 alone,
  against the size of image 1. The Rust matcher that chooses the sweep checks
  the epipoles of both images. Computed with the ground truths' focal lengths
  and poses for pairs at most five images apart, the two disagree on 33 pairs of
  `seattle_backyard`, 13 and 18 among them, and on 14 of `dino_dog_toy`. The
  matches are not affected. Not confirmed by running the command.
- **Proposed fix:** Return the sweep that was used from the Rust
  `match_image_pair`, and remove the Python check with its test.
- **Effort:** Small.
- **Risk:** Low.
