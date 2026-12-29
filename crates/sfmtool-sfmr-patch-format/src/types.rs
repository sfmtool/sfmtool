// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The in-memory form of a `.sfmr-patch.json` file, its rules, and its error.

use std::path::PathBuf;

use ndarray::{Array2, Array3};
use sfmtool_sfmr_format::{
    patch_normal, point_has_patch_surface, validate_patch_surface, world_space_unit_in_metres,
    PatchSurfaceColumns, PatchSurfaceContext, PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED,
    WORLD_SPACE_UNITS,
};

/// The value of a file's `format` key.
pub const SFMR_PATCH_FORMAT_NAME: &str = "sfmr-patch";

/// The version a writer writes, and the only one a reader reads.
pub const SFMR_PATCH_FORMAT_VERSION: u32 = 1;

/// The fewest observations a file holds: a point seen by fewer photographs
/// cannot be triangulated, so it is not a point.
pub const SFMR_PATCH_MIN_OBSERVATIONS: usize = 2;

/// The largest `R` a file may state. A grid of `R × R` texels is read into
/// memory, so the bound keeps a small file from asking for an enormous one;
/// patches are rendered at a few dozen texels a side.
pub const SFMR_PATCH_MAX_RESOLUTION: usize = 1024;

/// Check a file's `R` against `1..=SFMR_PATCH_MAX_RESOLUTION`.
pub(crate) fn check_resolution(r: usize) -> Result<(), String> {
    if (1..=SFMR_PATCH_MAX_RESOLUTION).contains(&r) {
        Ok(())
    } else {
        Err(format!(
            "resolution is {r}, not an integer from 1 to {SFMR_PATCH_MAX_RESOLUTION}"
        ))
    }
}

/// How far the stated `normal_xyz` and `half_extent` may differ from the ones
/// `u` and `v` give: each normal component by this much, and the half-extent
/// by this share of itself. Why they are checked is in
/// `specs/formats/sfmr-patch-file-format.md` § "`patch_frame`".
const DERIVED_FRAME_TOLERANCE: f64 = 1e-5;

/// What went wrong reading, writing or verifying a `.sfmr-patch.json` file.
#[derive(Debug, thiserror::Error)]
pub enum SfmrPatchError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("{operation} '{path}': {source}")]
    IoPath {
        operation: &'static str,
        path: PathBuf,
        source: std::io::Error,
    },

    /// What is wrong with the file at `path`, as `source` says. The readers
    /// return an error whose own message does not name the file inside this
    /// one.
    #[error("Failed to read '{path}': {source}")]
    InFile {
        /// The file.
        path: PathBuf,
        /// The error, never itself an `InFile`.
        source: Box<SfmrPatchError>,
    },

    /// The text is not JSON, or its JSON does not have the file's shape: a
    /// key missing or of the wrong type, or a key the format does not define.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// The data breaks a rule of the format.
    #[error("Invalid format: {0}")]
    InvalidFormat(String),
}

sfmtool_archive_io::impl_archive_file_error!(SfmrPatchError);

/// Where a file's patch came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SfmrPatchSource {
    /// The source `.sfmr` file's `content_xxh128`, 32 lowercase hex digits,
    /// or `None` for a reconstruction that was not read from a file.
    pub content_xxh128: Option<String>,
    /// The index of the point in the source reconstruction.
    pub point_index: u64,
    /// The unit of the source's world coordinates, one of the `.sfmr`
    /// `world_space_unit` names, or `None` where the source declares none.
    pub world_space_unit: Option<String>,
}

/// A file's patch surface: the point's height field and its status.
#[derive(Debug, Clone, PartialEq)]
pub struct SfmrPatchSurface {
    /// Whether the height field and the visibility bits state a measured
    /// surface.
    pub status: PatchSurfaceStatus,
    /// `(R, R)`, row `y` and column `x`: `-128` for an excluded texel, and
    /// otherwise a height code on the `.sfmr` height curve.
    pub height_codes_y_x: Array2<i8>,
}

/// One observation of the point, in track order.
#[derive(Debug, Clone, PartialEq)]
pub struct SfmrPatchObservation {
    /// The image's name, relative to its workspace.
    pub image_name: String,
    /// Where the photograph sees the patch's centre, in pixels, the centre of
    /// the top-left pixel at `(0.5, 0.5)`.
    pub keypoint_xy: [f32; 2],
    /// The image's camera centre in the source's world coordinates.
    pub camera_center_xyz: [f64; 3],
    /// `(R, R)`: whether this photograph shows the patch's surface at each
    /// texel. Present exactly when the file holds a patch surface.
    pub patch_visibility_y_x: Option<Array2<bool>>,
    /// `(R, R, 2)`: the photograph pixel each texel centre lands on, `NaN`
    /// where it lands on none.
    pub texel_pixels_y_x_xy: Array3<f32>,
}

/// The contents of one `.sfmr-patch.json` file: one point of a
/// reconstruction, its patch, and how each of its photographs sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct SfmrPatchData {
    /// Where the patch came from.
    pub source: SfmrPatchSource,
    /// The point's homogeneous position: `w = 1` and a Euclidean position, or
    /// `w = 0` and a direction (a point at infinity).
    pub position_xyzw: [f64; 4],
    /// The point's colour.
    pub color_rgb: [u8; 3],
    /// The root mean square, over the observations, of the pixel distance
    /// between the point's projection through the source's cameras and each
    /// keypoint, when the file was written.
    pub rms_reprojection_error_px: f64,
    /// The confidence in the point's normal, `0` (no support from the data)
    /// to `255` (fully derived from the data), where the source holds one.
    pub normal_confidence: Option<u8>,
    /// The patch frame's `u` half-extent vector, in scene units.
    pub patch_u_halfvec_xyz: [f32; 3],
    /// The patch frame's `v` half-extent vector, in scene units.
    pub patch_v_halfvec_xyz: [f32; 3],
    /// `R`, the edge of the texel grid every grid in the file shares.
    pub resolution: usize,
    /// The point's patch surface, where the source held one.
    pub patch_surface: Option<SfmrPatchSurface>,
    /// `(R, R, 4)` RGBA: the point's stored patch bitmap, where the source
    /// held one.
    pub patch_bitmap_y_x_rgba: Option<Array3<u8>>,
    /// Which observation the bitmap is the render of, or `None`.
    pub reference_observation: Option<usize>,
    /// The point's observations, in track order.
    pub observations: Vec<SfmrPatchObservation>,
}

/// What [`crate::read_sfmr_patch_metadata`] gives: everything but the grids.
#[derive(Debug, Clone, PartialEq)]
pub struct SfmrPatchMetadata {
    /// The file's version.
    pub version: u32,
    /// Where the patch came from.
    pub source: SfmrPatchSource,
    /// `R`.
    pub resolution: usize,
    /// Whether the file holds a patch surface, and its status.
    pub patch_surface_status: Option<PatchSurfaceStatus>,
    /// Whether the file holds a patch bitmap.
    pub has_patch_bitmap: bool,
    /// Each observation's image name, in track order.
    pub image_names: Vec<String>,
}

impl SfmrPatchData {
    /// `normalize(u × v)` as the `.sfmr` format derives a normal, or `None`
    /// for a degenerate frame.
    pub fn patch_normal(&self) -> Option<[f32; 3]> {
        patch_normal(self.patch_u_halfvec_xyz, self.patch_v_halfvec_xyz)
    }

    /// The patch's half-extent `sqrt(|u × v|)`, the unit its heights are in.
    pub fn patch_half_extent(&self) -> f64 {
        let u = self.patch_u_halfvec_xyz.map(f64::from);
        let v = self.patch_v_halfvec_xyz.map(f64::from);
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().sqrt()
    }

    /// The metadata of this value.
    pub fn metadata(&self) -> SfmrPatchMetadata {
        SfmrPatchMetadata {
            version: SFMR_PATCH_FORMAT_VERSION,
            source: self.source.clone(),
            resolution: self.resolution,
            patch_surface_status: self.patch_surface.as_ref().map(|s| s.status),
            has_patch_bitmap: self.patch_bitmap_y_x_rgba.is_some(),
            image_names: self
                .observations
                .iter()
                .map(|o| o.image_name.clone())
                .collect(),
        }
    }

    /// Check this value against every rule of the format, or say which one
    /// it breaks first. The writer refuses a value that breaks one, and the
    /// reader a file.
    pub fn validate(&self) -> Result<(), String> {
        validate_source(&self.source)?;
        let [x, y, z, w] = self.position_xyzw;
        if !self.position_xyzw.iter().all(|c| c.is_finite()) {
            return Err("point.position_xyzw holds a NaN or infinite value".to_string());
        }
        if w != 0.0 && w != 1.0 {
            return Err(format!(
                "point.position_xyzw has w = {w}; w is 1 for a finite point and 0 for a point \
                 at infinity"
            ));
        }
        if w == 0.0 && x == 0.0 && y == 0.0 && z == 0.0 {
            return Err("point.position_xyzw has w = 0 and a zero direction".to_string());
        }
        let rms = self.rms_reprojection_error_px;
        if !(rms.is_finite() && rms >= 0.0) {
            return Err(format!(
                "point.rms_reprojection_error_px is {rms}, not a finite value of at least 0"
            ));
        }
        if let Some(c) = self.normal_confidence.filter(|&c| w == 0.0 && c != 0) {
            return Err(format!(
                "point.normal_confidence is {c} for a point at infinity, whose normal is zero; \
                 it is 0 or null"
            ));
        }
        let (u, v) = (self.patch_u_halfvec_xyz, self.patch_v_halfvec_xyz);
        if !u.iter().chain(&v).all(|c| c.is_finite()) {
            return Err("patch_frame holds a NaN or infinite half-extent vector".to_string());
        }
        if !point_has_patch_surface(u, v) {
            return Err(
                "patch_frame's u is zero or u × v gives no normal, so the file holds no patch"
                    .to_string(),
            );
        }
        let r = self.resolution;
        check_resolution(r)?;
        let texels = r * r;
        if let Some(surface) = &self.patch_surface {
            if surface.height_codes_y_x.shape() != [r, r] {
                return Err(format!(
                    "patch_surface.height_codes_y_x has shape {:?}, not [{r}, {r}]",
                    surface.height_codes_y_x.shape()
                ));
            }
        }
        let excluded = |y: usize, x: usize| {
            self.patch_surface
                .as_ref()
                .is_some_and(|s| s.height_codes_y_x[[y, x]] == PATCH_HEIGHT_EXCLUDED)
        };
        let m = self.observations.len();
        if m < SFMR_PATCH_MIN_OBSERVATIONS {
            return Err(format!(
                "the file holds {m} observations, and a point needs at least \
                 {SFMR_PATCH_MIN_OBSERVATIONS}"
            ));
        }
        if let Some(k) = self.reference_observation {
            if k >= m {
                return Err(format!(
                    "reference_observation is {k}, past the {m} observations"
                ));
            }
        }
        if let Some(bitmap) = &self.patch_bitmap_y_x_rgba {
            if bitmap.shape() != [r, r, 4] {
                return Err(format!(
                    "patch_bitmap_y_x_rgba has shape {:?}, not [{r}, {r}, 4]",
                    bitmap.shape()
                ));
            }
        }
        for (k, obs) in self.observations.iter().enumerate() {
            sfmtool_archive_io::validate_image_name(&obs.image_name).map_err(|reason| {
                format!(
                    "observation {k}'s image_name {:?} is not a path relative to the workspace \
                     directory: {reason}",
                    obs.image_name
                )
            })?;
            if !obs.keypoint_xy.iter().all(|c| c.is_finite()) {
                return Err(format!(
                    "observation {k}'s keypoint_xy holds a NaN or infinite value"
                ));
            }
            if !obs.camera_center_xyz.iter().all(|c| c.is_finite()) {
                return Err(format!(
                    "observation {k}'s camera_center_xyz holds a NaN or infinite value"
                ));
            }
            if obs.texel_pixels_y_x_xy.shape() != [r, r, 2] {
                return Err(format!(
                    "observation {k}'s texel_pixels_y_x_xy has shape {:?}, not [{r}, {r}, 2]",
                    obs.texel_pixels_y_x_xy.shape()
                ));
            }
            for ((y, x), pixel) in obs
                .texel_pixels_y_x_xy
                .lanes(ndarray::Axis(2))
                .into_iter()
                .enumerate()
                .map(|(i, lane)| ((i / r, i % r), lane))
            {
                let (px, py) = (pixel[0], pixel[1]);
                if px.is_nan() != py.is_nan() || px.is_infinite() || py.is_infinite() {
                    return Err(format!(
                        "observation {k}'s texel_pixels_y_x_xy at texel ({y}, {x}) is \
                         [{px}, {py}]; a texel's pixel is two finite numbers or none"
                    ));
                }
                if excluded(y, x) && !px.is_nan() {
                    return Err(format!(
                        "observation {k}'s texel_pixels_y_x_xy at texel ({y}, {x}) is \
                         [{px}, {py}], and the texel is excluded; an excluded texel lands on no \
                         pixel"
                    ));
                }
            }
            match (&obs.patch_visibility_y_x, &self.patch_surface) {
                (Some(bits), Some(_)) if bits.shape() != [r, r] => {
                    return Err(format!(
                        "observation {k}'s patch_visibility_y_x has shape {:?}, not [{r}, {r}]",
                        bits.shape()
                    ));
                }
                (Some(_), None) => {
                    return Err(format!(
                        "observation {k} holds patch_visibility_y_x, and the file holds no \
                         patch_surface"
                    ));
                }
                (None, Some(_)) => {
                    return Err(format!(
                        "the file holds a patch_surface, and observation {k} holds no \
                         patch_visibility_y_x"
                    ));
                }
                _ => {}
            }
        }
        if let Some(surface) = &self.patch_surface {
            let columns = self.surface_columns(surface, texels);
            let ws = [w];
            validate_patch_surface(
                &columns,
                &PatchSurfaceContext {
                    w: &ws,
                    frame: Some((&u, &v)),
                    point_indexes: &vec![0; m],
                    bitmap_resolution: None,
                },
            )
            .map_err(|e| format!("patch_surface: {e}"))?;
        }
        Ok(())
    }

    /// The patch surface as the `.sfmr` columns of a one-point
    /// reconstruction hold it, for the rules those columns follow.
    fn surface_columns(&self, surface: &SfmrPatchSurface, texels: usize) -> PatchSurfaceColumns {
        let r = self.resolution;
        let row_bytes = texels.div_ceil(8);
        let mut bits = Array2::<u8>::zeros((self.observations.len(), row_bytes));
        for (k, obs) in self.observations.iter().enumerate() {
            if let Some(visible) = &obs.patch_visibility_y_x {
                let flat: Vec<bool> = visible.iter().copied().collect();
                let packed = sfmtool_sfmr_format::pack_visibility_bits(&flat);
                bits.row_mut(k)
                    .iter_mut()
                    .zip(packed)
                    .for_each(|(b, p)| *b = p);
            }
        }
        PatchSurfaceColumns {
            resolution: r,
            height_codes_y_x: surface
                .height_codes_y_x
                .clone()
                .into_shape_with_order((1, r, r))
                .expect("an R × R row"),
            visibility_y_x_bits: bits,
            status: ndarray::arr1(&[surface.status.code()]),
        }
    }

    /// Check the stated derived values of the patch frame against `u` and
    /// `v`.
    pub(crate) fn check_derived_frame(
        &self,
        normal_xyz: [f64; 3],
        half_extent: f64,
    ) -> Result<(), String> {
        let normal = self
            .patch_normal()
            .ok_or_else(|| "patch_frame's u × v gives no normal".to_string())?;
        if normal
            .iter()
            .zip(&normal_xyz)
            .any(|(&a, &b)| outside((f64::from(a) - b).abs(), DERIVED_FRAME_TOLERANCE))
        {
            return Err(format!(
                "patch_frame.normal_xyz is {normal_xyz:?}, and normalize(u × v) is {normal:?}"
            ));
        }
        let e = self.patch_half_extent();
        if outside((half_extent - e).abs(), DERIVED_FRAME_TOLERANCE * e) {
            return Err(format!(
                "patch_frame.half_extent is {half_extent}, and sqrt(|u × v|) is {e}"
            ));
        }
        Ok(())
    }
}

/// Check the provenance block.
fn validate_source(source: &SfmrPatchSource) -> Result<(), String> {
    if let Some(hash) = &source.content_xxh128 {
        sfmtool_archive_io::parse_hash(hash).map_err(|_| {
            format!("source.content_xxh128 {hash:?} is not 32 lowercase hex digits")
        })?;
    }
    if let Some(unit) = &source.world_space_unit {
        if world_space_unit_in_metres(unit).is_none() {
            let names: Vec<&str> = WORLD_SPACE_UNITS.iter().map(|&(name, _)| name).collect();
            return Err(format!(
                "source.world_space_unit {unit:?} is not one of {names:?}"
            ));
        }
    }
    Ok(())
}

/// Whether a difference is past its tolerance, a NaN difference included.
fn outside(difference: f64, tolerance: f64) -> bool {
    difference.is_nan() || difference > tolerance
}
