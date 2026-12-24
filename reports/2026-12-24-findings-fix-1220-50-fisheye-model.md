# Findings: fix-1220-50-fisheye-model

Findings made while adding COLMAP's `FISHEYE` camera model, on branch
`fix-1220-50-fisheye-model`, and outside that change.

## Spec

**`camera-views.md` says `OPENCV_FISHEYE` is the only fisheye model implemented** (low priority)
- Location: `specs/gui/camera-views.md`, the paragraph on `OPENCV_FISHEYE` in the list of COLMAP's fisheye models.
- Problem: it says "Currently the only fisheye model implemented in sfmtool", while the text above it says sfmtool reads all seven of COLMAP's fisheye models, which `CameraModel::is_fisheye` in `crates/sfmtool-core/src/camera/intrinsics.rs` confirms: they and `SFMTOOL_FISHEYE` are its eight.
- Proposed fix: remove the sentence.
- Effort: small.
- Risk: none.
