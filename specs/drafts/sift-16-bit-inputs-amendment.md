# 16-bit samples for the grey conversion and the readings (amendment)

**Status:** Draft

Amends [`../formats/sift-file-format.md`](../formats/sift-file-format.md)
§ Implementations, which states that every extraction backend reduces a 16-bit
image to 8 bits per channel before anything else and points back here. The
format's `feature_options.image_to_gray` § **Inputs** defines `R`, `G` and `B`
as each stored sample divided by its full-scale value, `2^d − 1`, which for a
16-bit image is 65535.

**What is to be built.** For a 16-bit image, the grey image that the detector
and the two readings (`sharpness` and `gradient_structure_tensor_xx_yy_xy`)
are computed from is made from the 16-bit samples divided by 65535, as
**Inputs** defines, rather than from the 8-bit samples
`round(c · 255 / 65535)` that the decoders give today. The thumbnail stays
8-bit, since its entry is `uint8`.

**Why.** Today a 16-bit image's grey samples carry at most 256 levels, so a
recorded `image_to_gray` without `quantize_bits`, or with `quantize_bits`
above 8, does not describe the grey image the features came from, and the
readings of a dark 16-bit image are coarser than its file holds.

**Open questions.**

- The `colmap` backend's detector reads the image through COLMAP's own
  decoder. Whether pycolmap can be handed 16-bit or floating-point grey
  samples, or whether that backend keeps 8-bit input and records a
  `quantize_bits` of 8 to say so, is to be decided.
- `sfmtool.fileio.read_image_rgb` and `ImageU8::read_rgb` in
  [`sfmtool-core`](../../crates/sfmtool-core/src/camera/image.rs) return
  8-bit pixels. The change needs a decode that keeps 16 bits, and a choice of
  whether the `sfmtool` and `opencv` backends take it as `u16` or as `f32`
  samples.
- Whether a file extracted from a 16-bit image before the change needs to be
  told apart from one after it. Its `feature_options` are the same, so its
  `feature_tool_xxh128` and its workspace's `feature_prefix_dir` would be the
  same while its features and readings differ.
