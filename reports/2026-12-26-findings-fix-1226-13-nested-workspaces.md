# Findings: fix-1226-13-nested-workspaces

Found on 2026-12-27 while making the searches for photographs leave out the
images of nested workspaces and of directories of pictures. They are outside
that change.

## Hygiene

**An unreadable `.camrig` in a nested workspace stops a solve of the outer one**

`find_covering_camrigs` in
[`camrig/resolver.py`](../src/sfmtool/camrig/resolver.py) reads every
`.camrig` below the workspace directory with `rglob("*.camrig")`, those of
nested workspaces included, and stops at the first one it cannot read. So a
file that belongs to another workspace, and that is not needed for any image
being solved, stops the command.

Verified on a copy of `test-data/images/seoul_bull_sculpture` that held an
output of `sfm undistort`, `pin2/`: with a file `pin2/broken.camrig` that is no
ZIP archive, `sfm solve -i . -o out.sfmr` in the copy took the 17 photographs
of the copy and stopped with `Error: could not read …/pin2/broken.camrig: ZIP
error: invalid Zip archive: Could not find EOCD`. A `.camrig` of a version this
release no longer reads would stop it in the same way.

A fix cannot simply leave out the `.camrig` files of nested workspaces: an
image of a nested workspace can be given to the outer one by name, and its
camera then comes from a `.camrig` that may lie beside it. A nested
workspace's `.camrig` could be read only when an image of the run is below the
same nested workspace, which `search_boundary_of` can tell.

**`sfm camrig create` receives the matched files in place of its pattern on Windows**

- **Location:** `create` in
  [`_commands/camrig.py`](../src/sfmtool/_commands/camrig.py) and `main` in
  [`cli.py`](../src/sfmtool/cli.py).
- **Problem:** On Windows, Click expands a wildcard in any argument itself,
  quoted or not, when it matches a file in the current directory. So `sfm
  camrig create 'near/*.jpg' near.camrig`, run from the rig root, receives the
  matched files and stops with `Got unexpected extra arguments`. Confirmed by
  running. The example `sfm camrig create 'images/*' my_images.camrig` of
  [camrig-command.md](../specs/cli/workspace/camrig-command.md) has this form.
  The `--pattern` of `camrig cp` and `estimate-intrinsics` and the value of
  `-r` pass through the same code, which was not confirmed to break them.
- **Proposed fix:** Call the command line with `windows_expand_args=False` and
  expand only the arguments that are lists of paths, or decide that only the
  shell expands.
- **Effort:** Small to medium: `sfm sift images/*.jpg` in a Windows shell
  depends on the expansion.
- **Risk:** Medium.

**The picture files of `sfm web-export` are searched as photographs**

- **Location:** `write_web_export` and the atlases it writes, in
  [`web_export.rs`](../crates/sfmtool-core/src/web_export.rs).
- **Problem:** The site holds pictures (`thumbs-N.jpg`, `patches-N.jpg`,
  `patches-coverage-N.png`), so a search of a workspace directory that holds an
  exported site takes them for photographs. Confirmed by running: with an
  export of `seoul_bull_sculpture_ground_truth_v02.sfmr` beside its 17
  photographs, `sfm ws mipmaps --check .` counted 19 images, the site's
  `patches-0.jpg` and `thumbs-0.jpg` among them. The command does not mark its
  output, because the directory is a site to publish and `--overwrite` accepts
  one that holds other files.
- **Proposed fix:** Decide whether the site may carry a
  `.sfm-not-photographs`, or put the pictures in a subdirectory that does.
- **Effort:** Small.
- **Risk:** Low.

**An interrupted `sfm undistort` leaves images that a search of the source workspace takes**

- **Location:** `undistort_reconstruction_images` in
  [`_undistort_images.py`](../src/sfmtool/_undistort_images.py).
- **Problem:** The command writes the images first and the output's
  `.sfm-workspace.json` last. A search leaves the output out only because of
  that file, so after an interrupted run a search of the source workspace takes
  the images written so far as photographs. Confirmed by running: a run
  stopped at its fourth image left three, and a search of the source workspace
  took 20 images for its 17 photographs.
- **Proposed fix:** Write the `.sfm-workspace.json` before the first image, and
  check what else then treats the unfinished output as a workspace.
- **Effort:** Small.
- **Risk:** Low.
