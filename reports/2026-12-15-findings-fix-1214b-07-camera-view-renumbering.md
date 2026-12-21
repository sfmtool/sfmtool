# Findings: fix-1214b-07-camera-view-renumbering

Findings made while making camera view, an eased entry into it and a held
camera follow their photograph across a renumbering, on branch
`fix-1214b-07-camera-view-renumbering`, outside that change.

## GUI

**Following a photograph by name picks the first image of that name where two share it**

- **Location:** `camera_lock::followed_image` in
  [`crates/sfm-explorer/src/camera_lock.rs`](../crates/sfm-explorer/src/camera_lock.rs).
- **Problem:** Camera view, an eased entry into it and a held camera find
  their photograph's new index as the first image with its name. The `.sfmr`
  image name rule ([`specs/formats/sfmr-file-format.md`](../specs/formats/sfmr-file-format.md)
  § `images/names.json.zst`) does not forbid two images with one name, and the
  reader accepts such a file, so after a renumbering that moves one of them
  the follow can land on the other, and a commit of a held camera would move
  the other one. Read from the code, not confirmed by running.
- **Proposed fix:** Refuse a repeated image name in the `.sfmr` writer and
  reader, as the `.kdf` format does, or follow through the version's image
  map instead of the name.
- **Effort:** Small to medium (the first is a format rule change).
- **Risk:** Low.

> _Status (2026-12-20): **Done** — an image appears in a reconstruction once: the `.sfmr` writer, reader (`read_sfmr` and `read_sfmr_image_names`) and verifier refuse a repeated image name through the new `sfmtool_archive_io::validate_unique_image_names`, as do `SfmrReconstruction::from_sfmr_data` (the Python `from_data`) and `clone_with_changes` through `ImageSet::check_unique_image_names`, with no `.sfmr` version change; `camera_lock::followed_image` relies on that, and the format, archive-io, Python-bindings, edit-history and glossary specs state the rule, branch `fix-1220-01-sfmr-unique-image-names`._
