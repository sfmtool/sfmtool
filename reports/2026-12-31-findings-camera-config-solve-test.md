# Findings from the camera config solve test

Findings made while changing `test_solve_uses_camera_config` on the branch
`camera-config-solve-test`, outside that change.

## Hygiene

**1. `test_solve_from_matches_with_range` solves images that the mapper can fail on**

- Location: `tests/test_solve.py:327` (`test_solve_from_matches_with_range`),
  and the `sift_workspace_once` docstring in the same file, which names
  `--range 5-12`.
- Problem: the test checks that `--range` limits the images and pairs written
  to the COLMAP database, but it also needs the incremental solve of images
  5-12 to succeed, and that solve is close to failing. The photographs as they
  are give a model of 3 images. With random noise of up to 3 grey levels added
  to them, 72 solves of the same images at the same cap of 1500 features
  (from the images, with `--range` replaced by copying only images 5-12)
  registered 3 images in 43 runs, 2 in 26, 6 in 2, and in one run the solve
  stopped with "Incremental mapping failed", which would fail the test. JPEGs
  decode to slightly different pixels on Apple silicon
  ([reading-and-writing-images.md](../specs/core/camera/reading-and-writing-images.md)),
  so the test could fail there. No such failure of this test has been seen in
  CI. A test's result should depend on what it asserts
  ([Tests assert something that can fail](../specs/STANDARDS.md#tests-assert-something-that-can-fail)).
- Proposed fix: use `--range 1-8`, also 8 images and at most 28 pairs, and
  correct the comment and the docstring. Images 1-8 registered 7 or 8 images
  in all of 80 solves, 40 with noise of up to 3 grey levels and 40 with up
  to 1.
- Effort: small. Risk: low.
