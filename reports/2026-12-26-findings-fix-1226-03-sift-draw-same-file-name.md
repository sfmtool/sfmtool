# Findings: fix-1226-03-sift-draw-same-file-name

Findings made while making `sfm sift --draw` write one drawing per image, on
branch `fix-1226-03-sift-draw-same-file-name`, outside that change. They come
from a search of `src/sfmtool` for output files named from an image or input
file's name. `sfm epipolar --pairs-dir` had the same problem, fixed on branch
`fix-1226-06-epipolar-pairs-dir`.

## Hygiene

**`sfm undistort -o` can write the undistorted images over the photographs**

- **Location:** [`src/sfmtool/_undistort_images.py`](../src/sfmtool/_undistort_images.py),
  `output_image_path = output_dir / image_name`, and the write of
  `.sfm-workspace.json` at the end of the same function.
- **Problem:** Each undistorted image is written at its image name under the
  output directory, and nothing checks that this is not the source image. With
  `-o` naming the reconstruction's own workspace, the source photographs are
  replaced by their undistorted versions and the workspace's
  `.sfm-workspace.json` by the output's, with no message. Confirmed by running
  it on a copy of `seoul_bull_sculpture`: the 8 photographs in the
  reconstruction changed, and the workspace's feature tool became
  `sfmtool-undistort`.
- **Proposed fix:** Refuse, before anything is written, an output directory
  that is the reconstruction's workspace or in which an output image would be
  one of the source images, and say so in
  [`undistort-command.md`](../specs/cli/image-processing/undistort-command.md).
- **Effort:** Small.
- **Risk:** Low. Only a run that destroys its input is refused.

> _Status (2026-12-26): **Done** — `sfm undistort` writes only to an output
> directory that is new or empty and refuses any other before writing, so it
> also keeps files that are not images of the reconstruction. The output of an
> earlier or interrupted run is refused too, until it is deleted. Branch
> `fix-1226-04-undistort-keeps-photographs`._

**`sfm heatmap` writes two images whose names flatten to one name over each other**

- **Location:** [`src/sfmtool/_commands/heatmap.py`](../src/sfmtool/_commands/heatmap.py),
  `_output_stem`.
- **Problem:** The output name is the image name without its extension, with `/`
  replaced by `__`. `p/a.jpg`, `p/a.png` and `p__a.jpg` all give
  `p__a_tracks.png`, so the later image replaces the heatmap of the earlier one
  with no message. Names that differ only in letter case collide too on a file
  system that ignores it. Confirmed by calling `_output_stem` on those names;
  the command was not run on such a reconstruction.
- **Proposed fix:** Work out every output name before drawing, and give the
  images that share one, compared without regard to letter case, a name that
  keeps the extension, or refuse them.
- **Effort:** Small.
- **Risk:** Low. Only names that collide change.

> _Status (2026-12-26): **Done** — when two images of the reconstruction would
> share a file name, compared without regard to letter case, every heatmap keeps
> its image's directory below the output directory, and its extension where two
> images of a directory still share a name, as `sfm epipolar --pairs-dir` does.
> That includes `f_1.jpg` and `f__1.jpg`, which shared `f_tracks_1.png`. Other
> reconstructions keep their names. Two images whose names differ only in letter
> case stop the command at the second, on a file system that ignores it. Branch
> `fix-1226-11-one-output-per-image`._

**`sfm render-patches` writes two images whose names flatten to one name over each other**

- **Location:** [`src/sfmtool/visualization/_patch_renderer.py`](../src/sfmtool/visualization/_patch_renderer.py),
  `render_patches`, the `stem` of `out_path`.
- **Problem:** The same flattened name without an extension as `sfm heatmap`
  uses. Confirmed by running `--mode wire` on a reconstruction whose first two
  images are `p/a.jpg` and `p/a.jpeg`: it prints `Rendered 17 image(s)` and
  leaves 16 files.
- **Proposed fix:** The same as for `sfm heatmap`, with one function that both
  use.
- **Effort:** Small.
- **Risk:** Low. Only names that collide change.

> _Status (2026-12-26): **Done** — as `sfm heatmap`, through the same function,
> `flat_picture_paths`. Branch
> `fix-1226-11-one-output-per-image`._

**`sfm to-nerfstudio` does not see names that differ only in letter case**

- **Location:** [`src/sfmtool/_to_nerfstudio.py`](../src/sfmtool/_to_nerfstudio.py),
  the `seen` check over `basenames`.
- **Problem:** The command refuses two images with the same file name, but
  compares the names with their letter case. On Windows, `q/C.jpg` and
  `s/c.jpg` pass the check and the second replaces the first in `images/`, so
  `transforms.json` gives two frames one photograph. Confirmed by running it:
  17 images are reported and 16 files are left.
- **Proposed fix:** Compare the names with `casefold()`, as `_shared_paths` in
  [`estimate_intrinsics.py`](../src/sfmtool/_commands/estimate_intrinsics.py)
  does.
- **Effort:** Small.
- **Risk:** Low. On a file system that tells letter case apart, a pair that is
  exported now would be refused; the export would not survive a copy to one
  that does not.

> _Status (2026-12-26): **Done** — the names are compared without regard to
> letter case, and the error names both images. Branch
> `fix-1226-11-one-output-per-image`._

**`sfm align` does not see inputs whose names differ only in letter case**

- **Location:** [`src/sfmtool/align/multi.py`](../src/sfmtool/align/multi.py),
  the `seen_names` check.
- **Problem:** The command refuses inputs that share a file name, but compares
  the names with their letter case. On Windows, `sfm align i1/K.sfmr
  i2/k.sfmr -o al` reports `Successfully aligned: 1/1` and leaves one file: the
  aligned reconstruction replaced the copy of the reference. Confirmed by
  running it.
- **Proposed fix:** Key `seen_names` by `input_path.name.casefold()`.
- **Effort:** Small.
- **Risk:** Low, as for `sfm to-nerfstudio`.

> _Status (2026-12-26): **Done** — `sfm align` compares the names without
> regard to letter case, as the command line gives them rather than as a link's
> target is named, and refuses two that would be one file before it reads
> either. Branch `fix-1226-09-outputs-not-replaced`._

**`image_files_to_sift_files` with `feature_path` writes one `.sift` file for images of the same name**

- **Location:** [`src/sfmtool/sift/extract.py`](../src/sfmtool/sift/extract.py),
  `feature_path / (p.name + ".sift")`.
- **Problem:** With `feature_path`, every `.sift` file goes into that one
  directory under its image's file name, so two images of the same name in
  different directories get one path and one file. Confirmed by running it on
  two such images. No command passes `feature_path`; only tests do, each with
  one image.
- **Proposed fix:** Remove the parameter, or raise a `ValueError` when two
  images give one path.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-26): **Done** — `feature_path` is removed, here and from
> `image_files_to_sift_files_opencv`, and the other options are keyword-only, so
> that an old call passing it by position fails. Branch
> `fix-1226-11-one-output-per-image`._

**The other commands and the viewer take the drawings of `sfm sift --draw` for photographs**

- **Location:** the callers of `expand_paths` in
  [`match.py`](../src/sfmtool/_commands/match.py),
  [`solve.py`](../src/sfmtool/_commands/solve.py),
  [`motion.py`](../src/sfmtool/_commands/motion.py),
  [`pick_images.py`](../src/sfmtool/_commands/pick_images.py) and
  [`ws.py`](../src/sfmtool/_commands/ws.py), the callers of
  `resolve_list_images` and `matches_image_filter` in
  [`_range_options.py`](../src/sfmtool/_commands/_range_options.py) that do not
  leave drawings out, `find_panorama_images` in
  [`pano2rig.py`](../src/sfmtool/rig/pano2rig.py), the image search in
  [`from_rig_config.py`](../src/sfmtool/camrig/from_rig_config.py), a pattern
  such as `x/*.jpg` given to `sfm camrig create`, and the folder search of
  *Add Images...* in
  [`add_images.rs`](../crates/sfm-explorer/src/add_images.rs).
- **Problem:** `sfm sift` leaves out files named with `.sift` before the
  extension, by `is_sift_drawing`. The others do not, so a search of a
  directory that holds drawings matches or solves them as images beside their
  photographs. Confirmed by running `sfm match --exhaustive y viz` with the
  drawings of three images in `viz`: it extracts features from the drawings and
  writes a file of 6 images. `sfm ws mipmaps` counted them as images too; the
  rest was read from the code. A slice such as `walk1[:30]` of a named list
  whose patterns match drawings also takes different images in `sfm sift` and
  in `sfm solve`, since only `sfm sift` leaves the drawings out before it counts.
- **Proposed fix:** Leave drawings out of every search and list, with the
  printed count, and add the rule to
  [workspace.md § Which files are photographs](../specs/workspace/workspace.md#which-files-are-photographs)
  and to the Rust rule in
  [`photograph_files.rs`](../crates/sfmtool-core/src/workspace/photograph_files.rs),
  bound to Python in place of `is_sift_drawing`.
- **Effort:** Medium.
- **Risk:** Low. A photograph that happens to be named so must then be named
  directly.
