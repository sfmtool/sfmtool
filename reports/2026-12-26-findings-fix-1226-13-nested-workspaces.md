# Findings: fix-1226-13-nested-workspaces

Found on 2026-12-27 while making the searches for photographs leave out the
images of nested workspaces. They are outside that change.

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
same nested workspace, which `nested_workspace_of` can tell.
