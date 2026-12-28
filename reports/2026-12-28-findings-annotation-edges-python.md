# Findings: annotation-edges-python

Findings made while building step 2 of the step plan in
`specs/drafts/geometric-annotations.md` on the branch
`annotation-edges-python`: the Python getter of a reconstruction's
annotations, the `Edges` line of `sfm inspect`, and `sfm merge` merging its
inputs' edges.

## Spec

**`sfm densify` could carry its input's edges by image name, and does not**

- **Location:** `densify_reconstruction` in `src/sfmtool/_densify.py`, which
  builds its result with `pycolmap_to_rust_sfmr`
  (`src/sfmtool/colmap/io.py`) and prints `edges_left_out_note`; the spec is
  `specs/cli/reconstruction/densify-command.md` § "Edges".
- **Problem:** the command's output shows the same photographs as its input:
  `save_colmap_binary` writes every image of the input under its name,
  `pycolmap.triangulate_points` keeps them, and `pycolmap_to_rust_sfmr`
  refuses an image without a pose. A vertex's pixel, tangent and side flags
  are stated in its photograph, so each stored edge is still true of the
  output. The command leaves the edges out because the output's images are
  listed in the image name order (`image_name_order` in
  `pycolmap_to_rust_sfmr`) while the input's are in whatever order it holds
  them (after `add_images`, and for rig frames, another one), so an image
  index of the input does not always name the same image of the output. A
  person who densifies a reconstruction with edges loses them, and is told
  so. Read from the code; not confirmed by running the command on an input
  whose images are out of name order. The same holds for the input's
  distance measurements, which
  `reports/2026-12-28-findings-annotations-draft-decisions.md` records. It
  breaks no section of `specs/STANDARDS.md`; the step plan's entry for this
  step asked for the edges to be carried if the images are the input's in
  the same order, and they are not always in that order.
- **Proposed fix:** map each image of the input to the image of the output
  with the same name, give each vertex (and each measurement endpoint) its
  image's index in the output, and pass both sections to the result with
  `clone_with_changes`, which checks them against the output's cameras.
  `sfmtool.analysis.merge_annotations` and `merge_measurements` do this
  mapping for one input when given an image mapping built from the names.
  The command then stops printing that it left the edges out, and its spec
  and `specs/core/reconstruction/stored-annotations.md` § "The commands" say
  that it carries them.
- **Effort:** small.
- **Risk:** low. The bundle adjustment may change a camera's parameters and
  not its image size, so no pixel leaves its image.

**The drafts index still describes the geometric-annotations draft as unbuilt**

- **Location:** `specs/drafts/README.md`, the row of
  `geometric-annotations.md`.
- **Problem:** the row's second column reads "New; would add a section to
  formats/sfmr-file-format.md", and the row says nothing of the steps built.
  The section is in the format since step 1 of the draft's step plan, and
  the draft's own status paragraph says which steps are built and where
  their text is. A reader of the index takes the draft for one with nothing
  built. It breaks no section of `specs/STANDARDS.md`.
- **Proposed fix:** say in the row that steps 1 and 2 are built and that the
  section of the format exists, as the draft's status paragraph does, and
  keep the row in step when a later step is built.
- **Effort:** small.
- **Risk:** none.
