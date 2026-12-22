# Findings: mipmap-linear-averaging

Findings made while averaging the levels of a photograph's pyramid in linear
light, through the `gamma` of the workspace's `mipmap_options`, on branch
`mipmap-linear-averaging`, outside that change.

## Hygiene

**The spherical tile stack's pyramid averages stored values**
- Location: `PatchPixel::box_avg_4` in `crates/sfmtool-core/src/spherical/per_tile_source_stack.rs` (the `u8`, `f32` and `f16` implementations), called by `warp_and_downsample_into`, which makes levels 1 and up of each tile's warped patch.
- Problem: this is a second 2 x 2 box pyramid beside `ImageU8::downsample_2x`, and it takes the mean of the sRGB-encoded values, which is darker than the light of the four pixels wherever they differ. `specs/core/camera/image-warping.md` § "Averaging in linear light" gives the reason a photograph's levels are not averaged that way. Two reduced copies of one photograph, one of each kind, now differ in brightness where there is texture. Found by reading the code; the effect on a consensus or an atlas was not measured.
- Proposed fix: average through a `Gamma` there too. The `f32` and `f16` patches hold the stored range `0 ..= 255`, so they need the decode and encode of a real value rather than the 256-entry tables. The PyO3 tests that hold the old means, and `specs/core/spherical/per-spherical-tile-source-stack.md`, change with it.
- Effort: small to medium.
- Risk: low to medium: the panorama's per-level consensus moves a little.

**Other filters of photographs average stored values (needs decision)**
- Location, all averaging sRGB-encoded values or a grey made from them:
  - the samplers' bilinear blend, and the anisotropic sampler's mean of its taps: `bilinear_taps`, `bilinear_all` and `aniso_pixel` in `crates/sfmtool-core/src/camera/remap.rs`, `accumulate` in `camera/remap/aniso_avx2.rs`, `sample_grid`, `sample_support_affine` and `sample_support_affine_aniso` in `camera/sampler/grid.rs`, and `bilinear_from_window` in `bench/normal/grown_plane/render.rs`;
  - the blur matching: `blur_tile` in `patch/blur_matched/blur.rs`, `box_downsample` in `patch/member_coherence/matrix.rs`, and `blur_to` in `reconstruction/inconsistent_colour/statistic.rs`, which blurs the common colour after encoding it as sRGB;
  - grey pyramids and blurs: `blur_downsample_2x` in `features/optical_flow/pyramid.rs` and its GPU copy in `features/optical_flow/gpu/pyramid_pipeline.rs`, `gaussian_blur` in `features/sift/scale_space.rs`, and `blurred_grey` in `bench/nearby/grey.rs`;
  - area resizes: `area_resize` in `camera/image/area_resize.rs`, under the thumbnails of `reconstruction/thumbnail.rs` and `features/sift/image_readings.rs`, and OpenCV's `INTER_AREA` in `src/sfmtool/sift/`, `src/sfmtool/_undistort_images.py` and `src/sfmtool/_to_nerfstudio.py`.
- Problem: each gives a darker result than the mean light where the values it averages differ. The anisotropic sampler and the blur matching are the closest to the pyramid's levels: a kernel compares a tile blurred by one of them with a tile whose blur came from a level or from the camera. The optical flow and SIFT compare greys of like processing, and a changed grey would change every stored feature; the thumbnails match OpenCV's byte for byte, which a test checks.
- Proposed fix: decide per group. Measure first for the anisotropic sampler and the blur matching, whose brightness readings the darkening biases; leave SIFT and the optical flow as they are.
- Effort: medium for the samplers (their AVX2 twin and gradients included), small for each blur.
- Risk: medium: every kernel's scores move, and a decode per tap costs time in the hottest loops.

**`sfm undistort` resamples a workspace's photographs through sRGB whatever the workspace's `gamma` (needs decision)**
- Location: the `warp.remap_aniso(image)` call in `src/sfmtool/_undistort_images.py`, and `PyWarpMap::remap_aniso` and `PyImagePyramid::new` in `crates/sfmtool-py/src/flow/warp.rs`, which pass `Gamma::SRGB`.
- Problem: with `--filter aniso` the command averages each photograph's pyramid through sRGB, because the binding is handed an array and takes no gamma, although the command has already read the source workspace's `mipmap_options`. A workspace that sets another `gamma` has it applied to every level the photograph cache makes and not to this one. `specs/cli/image-processing/undistort-command.md` says so. The two agree at the default; at `gamma` 1 they differ wherever there is texture.
- Proposed fix: decide whether `gamma` covers this pyramid. If it does, give `WarpMap.remap_aniso` and `ImagePyramid` a keyword `gamma`, `"sRGB"` by default, and have the command pass the source workspace's.
- Effort: small.
- Risk: low: the default output is unchanged.
