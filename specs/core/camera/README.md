# Camera Specifications

Camera models, the distortion kernels behind them, and the image-space
operations they support. Implemented in `crates/sfmtool-core/src/camera/`.

| Document | Description |
|----------|-------------|
| [camera-model-registry.md](camera-model-registry.md) | The single table that defines every camera model and both `SfmrCamera` conversions. |
| [sfmtool-pinhole-kernels.md](sfmtool-pinhole-kernels.md) | The `SFMTOOL_PINHOLE` model: a B-spline radial basis over a perspective base, and its forward/inverse kernels. |
| [sfmtool-fisheye-kernels.md](sfmtool-fisheye-kernels.md) | The `SFMTOOL_FISHEYE` model, sharing that B-spline machinery over a fisheye base, plus the monotonicity check. |
| [refit-camera-intrinsics.md](refit-camera-intrinsics.md) | Fitting a camera of one model to a camera of another over the angles where the source is trusted: one linear solve for the spline models, a small nonlinear fit for the COLMAP polynomials, and a report of what the target cannot represent. |
| [projection-jacobian.md](projection-jacobian.md) | Analytic ray-to-pixel derivatives — the shared basis for bundle adjustment and pose refinement. |
| [image-warping.md](image-warping.md) | Applying distort/undistort to whole images: warp maps, remapping, and pyramids; the samplers a patch tile is rendered with, and the sampler rule that picks one per view. |
| [reading-and-writing-images.md](reading-and-writing-images.md) | The one decoder and one encoder Rust and Python read and write image files with: `ImageU8::read_rgb` / `read_rgba` / `write` and their bindings, the `y_x_rgb` / `y_x_rgba` layout, the 8-bit rule, JPEG quality 95 by default, and the rule that EXIF orientation is ignored. |
| [hdr-to-srgb.md](hdr-to-srgb.md) | The one fixed conversion of HDR video frames (HLG or PQ, BT.2020) to 8-bit sRGB: BT.2100 signal to display light, one exposure, BT.709 primaries with negatives set to 0, the BT.2390 EETF on max(R, G, B) from 1000 to 203 cd/m², sRGB; `hdr_ycbcr_to_srgb` and the binding `write_image_from_hdr`. |
| [view-region-pyramids.md](view-region-pyramids.md) | Pyramids that hold only the rectangle of each level a read takes, which the samplers read with the whole pyramid's values; the tiled photograph, the kernel call's region pool, the regions a view keeps for reuse across a patch's renders, the tile-addressed path, and the render entry points a kernel reads a photograph through. |
| [photograph-cache.md](photograph-cache.md) | Decoded photograph pyramids shared across threads, keyed by file path under a byte budget: what the viewer's panels, its background steps and the display bitmap render read photographs through. |
| [mipmaps.md](mipmaps.md) | A large photograph's stored levels: the out-of-core tier of a workspace's photographs over 1536 px and the JPEG qualities and gamma its `mipmap_options` set, the region test for originals, the mip level files' names, record and encoding under `.sfm-mipmaps/`, how one build makes them, when they are current, the decode of a tile of one, or of a region of an original, from its restart intervals, the readers that still decode an original whole, and the measurements behind its qualities and file layout. |
| [ray-grid-projection.md](ray-grid-projection.md) | Splitting patch warps into model-free geometry and a camera-owned projection stage, to cut the per-pixel cost. |
| [epipolar-curves.md](epipolar-curves.md) | Epipolar geometry as curves rather than lines, for fisheye and other non-perspective cameras. |
