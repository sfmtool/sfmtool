// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Types for COLMAP binary I/O.

use std::collections::BTreeMap;

use thiserror::Error;

use sfmtool_sfmr_format::SfmrCamera;

/// Errors that can occur when reading or writing COLMAP binary files.
#[derive(Error, Debug)]
pub enum ColmapIoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{operation} '{path}': {source}")]
    IoPath {
        operation: &'static str,
        path: std::path::PathBuf,
        source: std::io::Error,
    },
    /// A camera read from a file has a model COLMAP defines and this crate does
    /// not translate.
    #[error(
        "camera {camera_id}: sfmtool does not read COLMAP's camera model {model} (ID {model_id}); \
         the models it reads are {}",
        colmap_camera_model_names().collect::<Vec<_>>().join(", ")
    )]
    UnsupportedModel {
        camera_id: u32,
        model_id: i32,
        model: &'static str,
    },
    /// A camera read from a file has a model ID COLMAP does not define.
    #[error("camera {camera_id}: unknown COLMAP camera model ID {model_id}")]
    UnknownModelId { camera_id: u32, model_id: i32 },
    #[error("Unknown camera model name: {0}")]
    UnknownModelName(String),
    #[error("Unexpected end of file in {0}")]
    UnexpectedEof(String),
    #[error("Invalid data: {0}")]
    InvalidData(String),
}

/// COLMAP sensor type enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColmapSensorType {
    Camera = 0,
    Imu = 1,
}

impl ColmapSensorType {
    pub fn from_i32(v: i32) -> Result<Self, ColmapIoError> {
        match v {
            0 => Ok(Self::Camera),
            1 => Ok(Self::Imu),
            _ => Err(ColmapIoError::InvalidData(format!(
                "Unknown sensor type: {}",
                v
            ))),
        }
    }
}

/// A COLMAP sensor identifier (type + id).
#[derive(Debug, Clone)]
pub struct ColmapSensor {
    pub sensor_type: ColmapSensorType,
    pub id: u32,
}

/// A non-reference sensor in a rig, with optional sensor_from_rig pose.
#[derive(Debug, Clone)]
pub struct ColmapRigSensor {
    pub sensor: ColmapSensor,
    /// sensor_from_rig transform. WXYZ quaternion + XYZ translation.
    pub sensor_from_rig: Option<([f64; 4], [f64; 3])>,
}

/// A COLMAP rig definition.
#[derive(Debug, Clone)]
pub struct ColmapRig {
    pub rig_id: u32,
    pub ref_sensor: Option<ColmapSensor>,
    pub non_ref_sensors: Vec<ColmapRigSensor>,
}

/// A data_id entry in a COLMAP frame (sensor + image mapping).
#[derive(Debug, Clone)]
pub struct ColmapDataId {
    pub sensor_type: ColmapSensorType,
    pub sensor_id: u32,
    pub data_id: u64,
}

/// A COLMAP frame (temporal instant with rig pose and image assignments).
#[derive(Debug, Clone)]
pub struct ColmapFrame {
    pub frame_id: u32,
    pub rig_id: u32,
    /// rig_from_world: WXYZ quaternion
    pub quaternion_wxyz: [f64; 4],
    /// rig_from_world: XYZ translation
    pub translation_xyz: [f64; 3],
    pub data_ids: Vec<ColmapDataId>,
}

/// A parsed COLMAP reconstruction with 0-based indices.
pub struct ColmapReconstruction {
    pub cameras: Vec<SfmrCamera>,
    pub image_names: Vec<String>,
    pub camera_indexes: Vec<u32>,
    pub quaternions_wxyz: Vec<[f64; 4]>,
    pub translations_xyz: Vec<[f64; 3]>,
    /// Per-image 2D keypoints: (x, y, point3d_0based_index_or_None)
    pub keypoints_per_image: Vec<Vec<Keypoint2D>>,
    pub positions_xyz: Vec<[f64; 3]>,
    pub colors_rgb: Vec<[u8; 3]>,
    pub reprojection_errors: Vec<f64>,
    /// Track observations per 3D point: list of (image_index, feature_index), 0-based
    pub tracks: Vec<Vec<(u32, u32)>>,
    /// Rig definitions from rigs.bin (None if no rigs.bin exists)
    pub rigs: Option<Vec<ColmapRig>>,
    /// Frame definitions from frames.bin (None if no frames.bin exists)
    pub frames: Option<Vec<ColmapFrame>>,
}

/// A 2D keypoint observation in an image.
pub struct Keypoint2D {
    pub x: f64,
    pub y: f64,
    /// 0-based index into positions_xyz, None if unobserved
    pub point3d_index: Option<u32>,
}

/// Data needed to write COLMAP binary files.
pub struct ColmapWriteData<'a> {
    pub cameras: &'a [SfmrCamera],
    pub image_names: &'a [String],
    pub camera_indexes: &'a [u32],
    pub quaternions_wxyz: &'a [[f64; 4]],
    pub translations_xyz: &'a [[f64; 3]],
    pub positions_xyz: &'a [[f64; 3]],
    pub colors_rgb: &'a [[u8; 3]],
    pub reprojection_errors: &'a [f64],
    /// Flat track observations, all 0-based.
    pub track_image_indexes: &'a [u32],
    pub track_feature_indexes: &'a [u32],
    pub track_point3d_indexes: &'a [u32],
    /// Per-image 2D keypoint positions (x, y)
    pub keypoints_per_image: &'a [Vec<[f64; 2]>],
    /// Optional rig definitions (written to rigs.bin)
    pub rigs: Option<&'a [ColmapRig]>,
    /// Optional frame definitions (written to frames.bin)
    pub frames: Option<&'a [ColmapFrame]>,
}

/// Camera model definitions: (model_id, model_name, num_params, param_names).
///
/// `param_names` is in the order of COLMAP's positional parameter array. The
/// names are a copy of those in `sfmtool-core`'s camera model registry, which
/// this crate does not depend on. The Python suite, which loads both crates,
/// compares the two in `test_camera_model_parameter_names_rust_bindings.py`.
/// `EQUIRECTANGULAR` is the exception: COLMAP's `w` and `h` are the size of the
/// panorama, which an [`SfmrCamera`] holds as its `width` and `height` and not
/// as parameters, so [`camera_params_to_array`] and
/// [`camera_params_from_array`] read and check them there.
const CAMERA_MODELS: &[(i32, &str, usize, &[&str])] = &[
    (
        0,
        "SIMPLE_PINHOLE",
        3,
        &["focal_length", "principal_point_x", "principal_point_y"],
    ),
    (
        1,
        "PINHOLE",
        4,
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
        ],
    ),
    (
        2,
        "SIMPLE_RADIAL",
        4,
        &[
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
        ],
    ),
    (
        3,
        "RADIAL",
        5,
        &[
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
        ],
    ),
    (
        4,
        "OPENCV",
        8,
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
            "tangential_distortion_p1",
            "tangential_distortion_p2",
        ],
    ),
    (
        5,
        "OPENCV_FISHEYE",
        8,
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
            "radial_distortion_k3",
            "radial_distortion_k4",
        ],
    ),
    (
        6,
        "FULL_OPENCV",
        12,
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
            "tangential_distortion_p1",
            "tangential_distortion_p2",
            "radial_distortion_k3",
            "radial_distortion_k4",
            "radial_distortion_k5",
            "radial_distortion_k6",
        ],
    ),
    (
        8,
        "SIMPLE_RADIAL_FISHEYE",
        4,
        &[
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
        ],
    ),
    (
        9,
        "RADIAL_FISHEYE",
        5,
        &[
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
        ],
    ),
    (
        10,
        "THIN_PRISM_FISHEYE",
        12,
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
            "tangential_distortion_p1",
            "tangential_distortion_p2",
            "radial_distortion_k3",
            "radial_distortion_k4",
            "thin_prism_sx1",
            "thin_prism_sy1",
        ],
    ),
    (
        11,
        "RAD_TAN_THIN_PRISM_FISHEYE",
        16,
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k0",
            "radial_distortion_k1",
            "radial_distortion_k2",
            "radial_distortion_k3",
            "radial_distortion_k4",
            "radial_distortion_k5",
            "tangential_distortion_p0",
            "tangential_distortion_p1",
            "thin_prism_s0",
            "thin_prism_s1",
            "thin_prism_s2",
            "thin_prism_s3",
        ],
    ),
    (
        14,
        "SIMPLE_FISHEYE",
        3,
        &["focal_length", "principal_point_x", "principal_point_y"],
    ),
    (
        15,
        "FISHEYE",
        4,
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
        ],
    ),
    (17, EQUIRECTANGULAR, 2, &["w", "h"]),
];

/// The COLMAP camera models the crate does not translate: (model_id,
/// model_name). With [`CAMERA_MODELS`] these are all the models of COLMAP
/// 4.2.1; `tests/test_colmap_interop.py` compares them with pycolmap's.
const UNSUPPORTED_CAMERA_MODELS: &[(i32, &str)] = &[
    (7, "FOV"),
    (12, "SIMPLE_DIVISION"),
    (13, "DIVISION"),
    (16, "EUCM"),
];

/// COLMAP's full 360° × 180° panorama.
const EQUIRECTANGULAR: &str = "EQUIRECTANGULAR";

/// How far, in pixels, an `EQUIRECTANGULAR` camera's `w` and `h` may be from
/// its image size and still describe that image: far above the rounding COLMAP
/// leaves when it rescales a camera, and far below a visible shift.
const PANORAMA_SIZE_TOLERANCE_PX: f64 = 0.01;

/// Look up the COLMAP integer model ID from a model name string.
pub fn colmap_model_id(model_name: &str) -> Result<i32, ColmapIoError> {
    CAMERA_MODELS
        .iter()
        .find(|(_, name, _, _)| *name == model_name)
        .map(|(id, _, _, _)| *id)
        .ok_or_else(|| ColmapIoError::UnknownModelName(model_name.to_string()))
}

/// The names of the COLMAP camera models the crate translates, in the order of
/// their COLMAP model IDs: the models a camera can be written to COLMAP as.
pub fn colmap_camera_model_names() -> impl ExactSizeIterator<Item = &'static str> {
    CAMERA_MODELS.iter().map(|(_, name, _, _)| *name)
}

/// The names of the COLMAP camera models the crate does not translate, in the
/// order of their COLMAP model IDs. A camera of one is refused on read with
/// [`ColmapIoError::UnsupportedModel`].
pub fn colmap_unsupported_camera_model_names() -> impl ExactSizeIterator<Item = &'static str> {
    UNSUPPORTED_CAMERA_MODELS.iter().map(|(_, name)| *name)
}

/// Look up the model name string from the COLMAP integer model ID of the camera
/// `camera_id`, which an error names.
pub(crate) fn colmap_model_name(
    camera_id: u32,
    model_id: i32,
) -> Result<&'static str, ColmapIoError> {
    if let Some((_, name, _, _)) = CAMERA_MODELS.iter().find(|(id, ..)| *id == model_id) {
        return Ok(name);
    }
    Err(
        match UNSUPPORTED_CAMERA_MODELS
            .iter()
            .find(|(id, _)| *id == model_id)
        {
            Some((_, model)) => ColmapIoError::UnsupportedModel {
                camera_id,
                model_id,
                model,
            },
            None => ColmapIoError::UnknownModelId {
                camera_id,
                model_id,
            },
        },
    )
}

/// Return the number of parameters for a given camera model name.
pub(crate) fn colmap_num_params(model_name: &str) -> Result<usize, ColmapIoError> {
    CAMERA_MODELS
        .iter()
        .find(|(_, name, _, _)| *name == model_name)
        .map(|(_, _, n, _)| *n)
        .ok_or_else(|| ColmapIoError::UnknownModelName(model_name.to_string()))
}

/// Convert an `SfmrCamera`'s named parameters to a positional array
/// matching the COLMAP binary format ordering. An `EQUIRECTANGULAR` camera has
/// no parameters of its own, and gives its image width and height as COLMAP's
/// `w` and `h`; one that has any is refused.
pub fn camera_params_to_array(camera: &SfmrCamera) -> Result<Vec<f64>, ColmapIoError> {
    let entry = CAMERA_MODELS
        .iter()
        .find(|(_, name, _, _)| *name == camera.model)
        .ok_or_else(|| ColmapIoError::UnknownModelName(camera.model.clone()))?;
    if entry.1 == EQUIRECTANGULAR {
        if let Some(name) = camera.parameters.keys().next() {
            return Err(ColmapIoError::InvalidData(format!(
                "Camera model EQUIRECTANGULAR has no parameters, but '{name}' was given"
            )));
        }
        return Ok(vec![f64::from(camera.width), f64::from(camera.height)]);
    }
    entry
        .3
        .iter()
        .map(|&name| {
            camera.parameters.get(name).copied().ok_or_else(|| {
                ColmapIoError::InvalidData(format!(
                    "Camera model {} missing parameter '{name}'",
                    camera.model
                ))
            })
        })
        .collect()
}

/// Convert a positional parameter array to a named `BTreeMap` for a camera of
/// the given model and image size.
///
/// COLMAP accepts an `EQUIRECTANGULAR` camera whose `w` and `h` are not its
/// image size, and projects into a `w × h` panorama then. An [`SfmrCamera`]
/// cannot hold one, so it is refused.
pub(crate) fn camera_params_from_array(
    model_name: &str,
    width: u32,
    height: u32,
    params: &[f64],
) -> Result<BTreeMap<String, f64>, ColmapIoError> {
    let entry = CAMERA_MODELS
        .iter()
        .find(|(_, name, _, _)| *name == model_name)
        .ok_or_else(|| ColmapIoError::UnknownModelName(model_name.to_string()))?;
    let param_names = entry.3;
    if params.len() != param_names.len() {
        return Err(ColmapIoError::InvalidData(format!(
            "Model {} expects {} params, got {}",
            model_name,
            param_names.len(),
            params.len()
        )));
    }
    if model_name == EQUIRECTANGULAR {
        let (w, h) = (params[0], params[1]);
        let off = (w - f64::from(width))
            .abs()
            .max((h - f64::from(height)).abs());
        // `max` drops a NaN, so each value is asked about on its own.
        if !w.is_finite() || !h.is_finite() || off > PANORAMA_SIZE_TOLERANCE_PX {
            return Err(ColmapIoError::InvalidData(format!(
                "an EQUIRECTANGULAR camera has w = {w}, h = {h} on a {width}x{height} image; \
                 sfmtool reads only a panorama that covers its whole image, whose w and h are \
                 the image width and height"
            )));
        }
        return Ok(BTreeMap::new());
    }
    let map = param_names
        .iter()
        .zip(params.iter())
        .map(|(&name, &val)| (name.to_string(), val))
        .collect();
    Ok(map)
}
