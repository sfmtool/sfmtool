# Findings from branch `fix-1220-13-colmap-param-names-test`

Findings made while adding a test that compares `sfmtool-colmap`'s camera
parameter names with the camera model registry's, on branch
`fix-1220-13-colmap-param-names-test`, outside that change.

## Spec

**Specs and comments say COLMAP has no distortion-free equidistant model and no equirectangular one, but COLMAP 4.2.1 has both**

- **Location:** the equidistant model:
  `specs/formats/sfmr-file-format.md` § "4. Cameras" ("COLMAP has no
  distortion-free equidistant model"), `specs/formats/colmap-interop.md`
  § "Camera models" ("One sfmtool model with no COLMAP counterpart"),
  `crates/sfmtool-colmap/src/colmap_io/types.rs` (the docs of
  `EQUIDISTANT_FISHEYE` and `EQUIDISTANT_FISHEYE_CARRIER`), the comment above
  the carrier tests in `crates/sfmtool-colmap/src/colmap_io/tests.rs`,
  `CameraModel::EquidistantFisheye`'s doc in
  `crates/sfmtool-core/src/camera/intrinsics.rs`, and the comment on
  `EQUIDISTANT_FISHEYE_CARRIER` in `src/sfmtool/camera/cameras.py`. The
  equirectangular model: `specs/core/camera/camera-model-registry.md`
  § "Python" ("since COLMAP cannot hold them") and § "Out of scope" ("every
  other model COLMAP has no entry for").
- **Problem:** pycolmap 4.2.1, which the `test` environment installs, lists
  `SIMPLE_FISHEYE` (ID 14, parameters `f, cx, cy`) and `EQUIRECTANGULAR` (ID 17,
  parameters `w, h`). `SIMPLE_FISHEYE` projected two test points to the same
  pixels as `SIMPLE_RADIAL_FISHEYE` with `k = 0`, so it is the map of
  `EQUIDISTANT_FISHEYE`. The behaviour the specs describe is right: the crate
  translates only IDs 0–6 and 8–11, and refuses any other ID on read. Only the
  reason given for the carrier and for the refusal is out of date. Whether
  pycolmap 4.1.1, the lowest version `pyproject.toml` accepts, has the two
  models was not checked.
- **Proposed fix:** say that the crate's table does not hold these models,
  rather than that COLMAP lacks them, and give the reason for keeping the
  carrier (a COLMAP without `SIMPLE_FISHEYE` can read it). Reading
  `SIMPLE_FISHEYE` as `EQUIDISTANT_FISHEYE` would be a separate feature.
- **Effort:** small.
- **Risk:** low; text only.
