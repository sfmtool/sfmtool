# File Format Specifications

The on-disk formats, one spec per format crate in `crates/`, plus the container
five of them are built on, specified once in
[archive-container.md](archive-container.md). Those five share the ZIP + zstd
primitives in `sfmtool-archive-io`, whose interface is in
[archive-io-crate.md](archive-io-crate.md). The sixth, the `.sfmr-patch.json`
patch file, is one JSON text rather than an archive.

Every format spec here is written to be read without this repository: it defines what
each stored value means and what a conforming file is, independently of the
operations this library performs on the data and of the code that implements
it, which each spec names once under **Implementations**. The standard is
stated in [../TEMPLATE.md](../TEMPLATE.md) ("File format specs stand alone")
and audited by the `audit-specs` skill. Two specs here are not format specs:
[archive-io-crate.md](archive-io-crate.md), which describes the Rust crate
behind the container and is kept beside the container spec it implements, and
[format-versions.md](format-versions.md), which says how the version of every
format changes and is kept beside the specs that follow it.

[colmap-interop.md](colmap-interop.md) is the exception: COLMAP defines its own
formats, so that spec describes how the `sfmtool-colmap` crate maps them onto
sfmtool's data rather than defining a format.

| Document | Crate | Description |
|----------|-------|-------------|
| [archive-container.md](archive-container.md) | — | The container the five archive formats are built on: ZIP with STORE, per-entry zstd, columnar binary entries, and the XXH128 section and whole-file hashes. |
| [archive-io-crate.md](archive-io-crate.md) | `sfmtool-archive-io` | The Rust crate that implements the container: entry-at-a-time read and write primitives, whole-archive parallel reads, section-digest folding and atomic file writes. |
| [format-versions.md](format-versions.md) | all six format crates | How a format's version changes: when a change needs a new version, what the change consists of, the read window (the current version and every version the previous release wrote), dropping a version one release after the release notes announce it, and the Format versions and Version History sections a format spec carries. |
| [kdf-file-format.md](kdf-file-format.md) | `sfmtool-kdf-format` | Immutable chunked randomized kd-forests over one shared descriptor corpus, with optional SIFT origins and geometry. |
| [sfmr-file-format.md](sfmr-file-format.md) | `sfmtool-sfmr-format` | The `.sfmr` reconstruction container: sections, schemas, point IDs, and the coordinate-system conventions everything else inherits. |
| [matches-file-format.md](matches-file-format.md) | `sfmtool-matches-format` | The `.matches` container: the cluster backbone, its members, and the derived cluster-patch sections. |
| [sift-file-format.md](sift-file-format.md) | `sfmtool-sift-format` | The `.sift` feature file: the zip entries holding keypoints, descriptors and thumbnail, their descending-size ordering, and the hashes that identify the extraction. |
| [sift-file-format-measurements.md](sift-file-format-measurements.md) | — | The measurements behind the image readings a `.sift` records and a `.sfmr` copies: why the sharpness is the Laplacian's variance, why the gradient structure tensor is recorded beside it, why the reading image is 480 pixels, and the measures not chosen. |
| [camrig-file-format.md](camrig-file-format.md) | `sfmtool-camrig-format` | The `.camrig` camera-rig description and its pattern matching. |
| [sfmr-patch-file-format.md](sfmr-patch-file-format.md) | `sfmtool-sfmr-patch-format` | The `.sfmr-patch.json` patch file: one point of a reconstruction with its patch frame, patch surface and bitmap, and per photograph the keypoint, camera centre, visibility bits and the pixel each texel lands on, as readable JSON. |
| [sfmtool-camera-models.md](sfmtool-camera-models.md) | — | The `SFMTOOL_PINHOLE` and `SFMTOOL_FISHEYE` camera models as they appear on disk. Kernels in [../core/camera/](../core/camera/README.md). |
| [colmap-interop.md](colmap-interop.md) | `sfmtool-colmap` | Reading and writing COLMAP's binary model and SQLite database: ID remapping, the camera models it translates, and where the coordinate conversion happens. |
