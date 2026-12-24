# Findings: fix-1220-26-colmap-model-docs

Findings made while correcting what the specs and comments say about COLMAP's
camera models, on branch `fix-1220-26-colmap-model-docs`, and outside that
change.

## Hygiene

**Name the camera model when a COLMAP file has one sfmtool does not translate**
- Location: `crates/sfmtool-colmap/src/colmap_io/types.rs`, `ColmapIoError::UnknownModelId` and `colmap_model_name`; `src/sfmtool/camera/cameras.py`, `pycolmap_camera_to_intrinsics`.
- Problem: `sfm from-colmap-bin` on a model whose camera is COLMAP's `SIMPLE_FISHEYE` stops with "Unknown camera model ID: 14", and one with `EQUIRECTANGULAR` with ID 17. The message gives neither the model's name nor the models that are read, and COLMAP does know the ID. The conversion from a pycolmap camera names `SIMPLE_FISHEYE`, `EUCM` and `FOV` ("unknown camera model: SIMPLE_FISHEYE"), but for `EQUIRECTANGULAR` it says "missing parameter 'focal_length_x' for camera model 'EQUIRECTANGULAR'", because sfmtool has a model of that name with other parameters. Run with pycolmap 4.2.1.
- Proposed fix: keep the names of the seven COLMAP models that the crate does not translate (`specs/formats/colmap-interop.md` § "Camera models") beside its table, and have the error name the model and say that sfmtool does not read it; in `pycolmap_camera_to_intrinsics`, refuse a model outside `CAMERA_MODEL_NAMES` by name.
- Effort: small.
- Risk: low.

> _Status (2026-12-23): **Partially done** — COLMAP's `SIMPLE_FISHEYE` (ID 14) is now read as itself, so six models are not translated instead of seven. The errors for those six are unchanged, branch `fix-1220-48-simple-fisheye-name`._
>
> _Status (2026-12-23): **Partially done** — COLMAP's `EQUIRECTANGULAR` (ID 17) is now read as itself, so five models are not translated: `FOV`, `SIMPLE_DIVISION`, `DIVISION`, `FISHEYE` and `EUCM`. The errors for those five are unchanged, branch `fix-1220-49-equirectangular-full-sphere`._
>
> _Status (2026-12-24): **Partially done** — COLMAP's `FISHEYE` (ID 15) is now read as itself, so four models are not translated: `FOV`, `SIMPLE_DIVISION`, `DIVISION` and `EUCM`. The errors for those four are unchanged, branch `fix-1220-50-fisheye-model`._

**A refit of a full panorama to a fisheye model covers only the half in front of the camera** (low priority)
- Location: `crates/sfmtool-core/src/camera/refit_intrinsics.rs`, `image_corner_deg`.
- Problem: for a source with no trusted bound the fit reaches to the incidence angle of the far image corner. The corners of a full-sphere `EQUIRECTANGULAR` image are the poles, 90° off the axis, while the middle of its left and right edges is 180° off, so the corner is not the largest angle of the image. `CameraIntrinsics.refit("SIMPLE_RADIAL_FISHEYE")` of a 2000×1000 panorama fits over 90° and returns a camera with an rms of 73.9 px, which `--camera-model` prints and uses; `PINHOLE`, `OPENCV`, `OPENCV_FISHEYE` and `THIN_PRISM_FISHEYE` are refused.
- Proposed fix: decide whether an `EQUIRECTANGULAR` source is refused, as it already is as a target, or fitted over the largest angle of the corners and the edge midpoints.
- Effort: small.
- Risk: low.

> _Status (2026-12-23): **Done** — an `EQUIRECTANGULAR` camera is refused as the source of a refit to any model (`RefitError::PanoramaSource`), as it is as a target, since it is always the full sphere, branch `fix-1220-49-equirectangular-full-sphere`._
