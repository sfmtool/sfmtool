// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use super::registry::MODEL_COUNT;
use super::*;
use approx::assert_relative_eq;
use sfmtool_sfmr_format::SfmrCamera;

/// The reason a camera is refused for its model name, parameters or size.
fn refusal(camera: &SfmrCamera) -> CameraParameterError {
    match CameraIntrinsics::try_from(camera) {
        Err(CameraIntrinsicsError::Parameters(error)) => error,
        other => panic!("not refused for its parameters: {other:?}"),
    }
}

// -----------------------------------------------------------------------
// Helper: build test instances for each model
// -----------------------------------------------------------------------

fn pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn simple_pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn simple_radial() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleRadial {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.1,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn radial() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Radial {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.1,
            radial_distortion_k2: -0.05,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn opencv() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::OpenCV {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.1,
            radial_distortion_k2: -0.05,
            tangential_distortion_p1: 0.001,
            tangential_distortion_p2: -0.002,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn opencv_fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::OpenCVFisheye {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.1,
            radial_distortion_k2: -0.05,
            radial_distortion_k3: 0.01,
            radial_distortion_k4: -0.005,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn full_opencv() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::FullOpenCV {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.1,
            radial_distortion_k2: -0.05,
            tangential_distortion_p1: 0.001,
            tangential_distortion_p2: -0.002,
            radial_distortion_k3: 0.01,
            radial_distortion_k4: -0.005,
            radial_distortion_k5: 0.002,
            radial_distortion_k6: -0.001,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn simple_radial_fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleRadialFisheye {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.05,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn radial_fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::RadialFisheye {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.05,
            radial_distortion_k2: -0.02,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn thin_prism_fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::ThinPrismFisheye {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.05,
            radial_distortion_k2: -0.02,
            tangential_distortion_p1: 0.001,
            tangential_distortion_p2: -0.001,
            radial_distortion_k3: 0.005,
            radial_distortion_k4: -0.003,
            thin_prism_sx1: 0.001,
            thin_prism_sy1: -0.001,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn rad_tan_thin_prism_fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::RadTanThinPrismFisheye {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k0: 0.01,
            radial_distortion_k1: 0.02,
            radial_distortion_k2: -0.01,
            radial_distortion_k3: 0.005,
            radial_distortion_k4: -0.003,
            radial_distortion_k5: 0.001,
            tangential_distortion_p0: 0.001,
            tangential_distortion_p1: -0.001,
            thin_prism_s0: 0.001,
            thin_prism_s1: -0.001,
            thin_prism_s2: 0.0005,
            thin_prism_s3: -0.0005,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn equirectangular() -> CameraIntrinsics {
    // Equirectangular with same principal point (320, 240) as other test cameras
    CameraIntrinsics {
        model: CameraModel::Equirectangular,
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn simple_fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleFisheye {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Fisheye {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn sfmtool_fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SfmtoolFisheye {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_theta_max: 2.0,
            bspline: vec![-0.001, -0.004, -0.01, -0.02, -0.03, -0.05, -0.07, -0.09],
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn sfmtool_pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SfmtoolPinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_rho_max: 0.9,
            bspline: vec![
                0.0008, 0.0031, 0.0075, 0.0142, 0.0236, 0.0361, 0.052, 0.0718,
            ],
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

/// One camera of every registered model, which
/// `all_cameras_covers_every_registered_model` checks. Crate-visible so a test
/// elsewhere that must classify every model, such as the bundle adjustment's
/// focal release set, can walk the same corpus.
pub(crate) fn all_cameras() -> Vec<CameraIntrinsics> {
    vec![
        pinhole(),
        simple_pinhole(),
        simple_radial(),
        radial(),
        opencv(),
        opencv_fisheye(),
        simple_radial_fisheye(),
        radial_fisheye(),
        thin_prism_fisheye(),
        rad_tan_thin_prism_fisheye(),
        full_opencv(),
        equirectangular(),
        simple_fisheye(),
        fisheye(),
        sfmtool_fisheye(),
        sfmtool_pinhole(),
    ]
}

// -----------------------------------------------------------------------
// Intrinsic matrix: K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
// -----------------------------------------------------------------------

#[test]
fn intrinsic_matrix_pinhole() {
    let cam = pinhole();
    let k = cam.intrinsic_matrix();
    assert_relative_eq!(k[(0, 0)], 500.0);
    assert_relative_eq!(k[(1, 1)], 502.0);
    assert_relative_eq!(k[(0, 2)], 320.0);
    assert_relative_eq!(k[(1, 2)], 240.0);
    assert_relative_eq!(k[(0, 1)], 0.0);
    assert_relative_eq!(k[(1, 0)], 0.0);
    assert_relative_eq!(k[(2, 0)], 0.0);
    assert_relative_eq!(k[(2, 1)], 0.0);
    assert_relative_eq!(k[(2, 2)], 1.0);
}

// Single-focal models use fx = fy = f

#[test]
fn intrinsic_matrix_simple_pinhole() {
    let cam = simple_pinhole();
    let k = cam.intrinsic_matrix();
    assert_relative_eq!(k[(0, 0)], 500.0);
    assert_relative_eq!(k[(1, 1)], 500.0);
    assert_relative_eq!(k[(0, 2)], 320.0);
    assert_relative_eq!(k[(1, 2)], 240.0);
    assert_relative_eq!(k[(2, 2)], 1.0);
}

// Distortion parameters do not affect K

#[test]
fn intrinsic_matrix_ignores_distortion() {
    // All distortion models should produce the same K when they share fx, fy, cx, cy.
    let cam_opencv = opencv();
    let cam_fisheye = opencv_fisheye();
    let cam_full = full_opencv();

    for cam in [&cam_opencv, &cam_fisheye, &cam_full] {
        let k = cam.intrinsic_matrix();
        assert_relative_eq!(k[(0, 0)], 500.0);
        assert_relative_eq!(k[(1, 1)], 502.0);
        assert_relative_eq!(k[(0, 2)], 320.0);
        assert_relative_eq!(k[(1, 2)], 240.0);
        assert_relative_eq!(k[(2, 2)], 1.0);
        // Off-diagonal zeros
        assert_relative_eq!(k[(0, 1)], 0.0);
        assert_relative_eq!(k[(1, 0)], 0.0);
        assert_relative_eq!(k[(2, 0)], 0.0);
        assert_relative_eq!(k[(2, 1)], 0.0);
    }

    // Single-focal models with distortion
    let cam_sr = simple_radial();
    let cam_r = radial();
    for cam in [&cam_sr, &cam_r] {
        let k = cam.intrinsic_matrix();
        assert_relative_eq!(k[(0, 0)], 500.0);
        assert_relative_eq!(k[(1, 1)], 500.0);
        assert_relative_eq!(k[(0, 2)], 320.0);
        assert_relative_eq!(k[(1, 2)], 240.0);
    }
}

// -----------------------------------------------------------------------
// model_name() returns COLMAP-compatible string for each variant
// -----------------------------------------------------------------------

#[test]
fn model_name_all_variants() {
    let expected = [
        "PINHOLE",
        "SIMPLE_PINHOLE",
        "SIMPLE_RADIAL",
        "RADIAL",
        "OPENCV",
        "OPENCV_FISHEYE",
        "SIMPLE_RADIAL_FISHEYE",
        "RADIAL_FISHEYE",
        "THIN_PRISM_FISHEYE",
        "RAD_TAN_THIN_PRISM_FISHEYE",
        "FULL_OPENCV",
        "EQUIRECTANGULAR",
        "SIMPLE_FISHEYE",
        "FISHEYE",
        "SFMTOOL_FISHEYE",
        "SFMTOOL_PINHOLE",
    ];
    assert_eq!(all_cameras().len(), expected.len());
    for (cam, name) in all_cameras().iter().zip(expected.iter()) {
        assert_eq!(cam.model_name(), *name);
    }
}

// -----------------------------------------------------------------------
// focal_lengths(): dual-focal models return (fx, fy), single-focal return (f, f)
// -----------------------------------------------------------------------

#[test]
fn focal_lengths_dual_focal() {
    let cam = pinhole();
    assert_eq!(cam.focal_lengths(), (500.0, 502.0));
}

#[test]
fn focal_lengths_single_focal() {
    for cam in [simple_pinhole(), simple_radial(), radial()] {
        let (fx, fy) = cam.focal_lengths();
        assert_relative_eq!(fx, 500.0);
        assert_relative_eq!(fy, 500.0);
    }
}

// -----------------------------------------------------------------------
// principal_point() extracts (cx, cy) from all model variants
// -----------------------------------------------------------------------

#[test]
fn principal_point_all_models() {
    for cam in all_cameras() {
        assert_eq!(cam.principal_point(), (320.0, 240.0));
    }
}

// -----------------------------------------------------------------------
// has_distortion(): false for pure pinhole, true for models with k/p params
// -----------------------------------------------------------------------

#[test]
fn has_distortion_false_for_pinhole_models() {
    assert!(!pinhole().has_distortion());
    assert!(!simple_pinhole().has_distortion());
}

#[test]
fn has_distortion_true_for_distortion_models() {
    assert!(simple_radial().has_distortion());
    assert!(radial().has_distortion());
    assert!(opencv().has_distortion());
    assert!(opencv_fisheye().has_distortion());
    assert!(full_opencv().has_distortion());
}

#[test]
fn has_distortion_false_for_zero_coefficient_models() {
    // Distortion-capable models with all-zero coefficients are effectively pinhole
    let sr = CameraIntrinsics {
        model: CameraModel::SimpleRadial {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    assert!(!sr.has_distortion());

    let r = CameraIntrinsics {
        model: CameraModel::Radial {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.0,
            radial_distortion_k2: 0.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    assert!(!r.has_distortion());

    let cv = CameraIntrinsics {
        model: CameraModel::OpenCV {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.0,
            radial_distortion_k2: 0.0,
            tangential_distortion_p1: 0.0,
            tangential_distortion_p2: 0.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    assert!(!cv.has_distortion());

    let fe = CameraIntrinsics {
        model: CameraModel::OpenCVFisheye {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.0,
            radial_distortion_k2: 0.0,
            radial_distortion_k3: 0.0,
            radial_distortion_k4: 0.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    assert!(!fe.has_distortion());

    let full = CameraIntrinsics {
        model: CameraModel::FullOpenCV {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.0,
            radial_distortion_k2: 0.0,
            tangential_distortion_p1: 0.0,
            tangential_distortion_p2: 0.0,
            radial_distortion_k3: 0.0,
            radial_distortion_k4: 0.0,
            radial_distortion_k5: 0.0,
            radial_distortion_k6: 0.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    assert!(!full.has_distortion());
}

#[test]
fn has_distortion_on_camera_model_directly() {
    // Test CameraModel::has_distortion directly
    assert!(!CameraModel::Pinhole {
        focal_length_x: 500.0,
        focal_length_y: 500.0,
        principal_point_x: 320.0,
        principal_point_y: 240.0,
    }
    .has_distortion());

    assert!(CameraModel::SimpleRadial {
        focal_length: 500.0,
        principal_point_x: 320.0,
        principal_point_y: 240.0,
        radial_distortion_k1: 0.01,
    }
    .has_distortion());

    // Zero k1 → no effective distortion
    assert!(!CameraModel::SimpleRadial {
        focal_length: 500.0,
        principal_point_x: 320.0,
        principal_point_y: 240.0,
        radial_distortion_k1: 0.0,
    }
    .has_distortion());
}

// -----------------------------------------------------------------------
// SfmrCamera serialization round-trip preserves all parameters
// -----------------------------------------------------------------------

#[test]
fn sfmr_camera_round_trip_all_models() {
    for cam in all_cameras() {
        let sfmr: SfmrCamera = SfmrCamera::from(&cam);
        let restored = CameraIntrinsics::try_from(&sfmr)
            .unwrap_or_else(|e| panic!("round-trip failed for {}: {e}", cam.model_name()));
        assert_eq!(
            cam,
            restored,
            "round-trip mismatch for {}",
            cam.model_name()
        );
    }
}

// -----------------------------------------------------------------------
// The registry: every variant registered, and every name pinned
// -----------------------------------------------------------------------

/// Every registered model's name, with the exact parameter-name set it
/// writes, in `BTreeMap` (lexicographic) order.
///
/// Deliberately hand-written, and deliberately not derived from the registry.
/// Both serialization directions now take their keys from one field
/// identifier, so renaming a field renames the on-disk key on *both* sides at
/// once and every round-trip assertion still passes. This table is the only
/// thing that would notice — the same hazard, and the same remedy, as
/// `entry_names_are_pinned` in the format crates.
///
/// The two sfmtool spline models have variable-length parameter lists; their
/// entries below pin the eight-coefficient cameras `sfmtool_fisheye()` and
/// `sfmtool_pinhole()` build.
const GOLDEN_MODEL_PARAMETERS: &[(&str, &[&str])] = &[
    (
        "PINHOLE",
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
        ],
    ),
    (
        "SIMPLE_PINHOLE",
        &["focal_length", "principal_point_x", "principal_point_y"],
    ),
    (
        "SIMPLE_RADIAL",
        &[
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
        ],
    ),
    (
        "RADIAL",
        &[
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
        ],
    ),
    (
        "OPENCV",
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
        "OPENCV_FISHEYE",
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
        "SIMPLE_RADIAL_FISHEYE",
        &[
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
        ],
    ),
    (
        "RADIAL_FISHEYE",
        &[
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
        ],
    ),
    (
        "THIN_PRISM_FISHEYE",
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
            "radial_distortion_k3",
            "radial_distortion_k4",
            "tangential_distortion_p1",
            "tangential_distortion_p2",
            "thin_prism_sx1",
            "thin_prism_sy1",
        ],
    ),
    (
        "RAD_TAN_THIN_PRISM_FISHEYE",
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
        "FULL_OPENCV",
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
            "radial_distortion_k3",
            "radial_distortion_k4",
            "radial_distortion_k5",
            "radial_distortion_k6",
            "tangential_distortion_p1",
            "tangential_distortion_p2",
        ],
    ),
    ("EQUIRECTANGULAR", &[]),
    (
        "SIMPLE_FISHEYE",
        &["focal_length", "principal_point_x", "principal_point_y"],
    ),
    (
        "FISHEYE",
        &[
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
        ],
    ),
    (
        "SFMTOOL_FISHEYE",
        &[
            "bspline_c0",
            "bspline_c1",
            "bspline_c2",
            "bspline_c3",
            "bspline_c4",
            "bspline_c5",
            "bspline_c6",
            "bspline_c7",
            "bspline_coeff_count",
            "bspline_theta_max",
            "focal_length",
            "principal_point_x",
            "principal_point_y",
        ],
    ),
    (
        "SFMTOOL_PINHOLE",
        &[
            "bspline_c0",
            "bspline_c1",
            "bspline_c2",
            "bspline_c3",
            "bspline_c4",
            "bspline_c5",
            "bspline_c6",
            "bspline_c7",
            "bspline_coeff_count",
            "bspline_rho_max",
            "focal_length",
            "principal_point_x",
            "principal_point_y",
        ],
    ),
];

/// The fixture corpus covers every registered model, exactly once.
///
/// The compiler already forces a new `CameraModel` variant into the registry
/// (`model_name` and `fixed_arity_params` go non-exhaustive otherwise). This
/// closes the remaining half: a registered model that nothing here exercises.
#[test]
fn all_cameras_covers_every_registered_model() {
    let cameras = all_cameras();
    assert_eq!(
        cameras.len(),
        MODEL_COUNT,
        "all_cameras() has {} entries but the registry holds {MODEL_COUNT} models — \
         a new camera model needs a fixture here and an entry in \
         GOLDEN_MODEL_PARAMETERS",
        cameras.len()
    );

    let mut names: Vec<&str> = cameras.iter().map(|c| c.model_name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(
        names.len(),
        MODEL_COUNT,
        "all_cameras() exercises the same model twice and misses another"
    );
}

/// Model names and parameter names are what they were, for every model.
#[test]
fn model_and_parameter_names_are_pinned() {
    assert_eq!(
        GOLDEN_MODEL_PARAMETERS.len(),
        MODEL_COUNT,
        "GOLDEN_MODEL_PARAMETERS is missing a registered model"
    );

    for cam in all_cameras() {
        let name = cam.model_name();
        let (_, expected) = GOLDEN_MODEL_PARAMETERS
            .iter()
            .find(|(golden, _)| *golden == name)
            .unwrap_or_else(|| panic!("model '{name}' is not pinned in GOLDEN_MODEL_PARAMETERS"));

        let sfmr: SfmrCamera = SfmrCamera::from(&cam);
        assert_eq!(
            sfmr.model, name,
            "SfmrCamera.model disagrees with CameraModel::model_name()"
        );

        let written: Vec<&str> = sfmr.parameters.keys().map(String::as_str).collect();
        assert_eq!(
            written, *expected,
            "parameter names for '{name}' changed — if this is deliberate it is an \
             on-disk format change, not a rename"
        );
    }
}

// -----------------------------------------------------------------------
// TryFrom rejects unknown models and missing parameters
// -----------------------------------------------------------------------

#[test]
fn try_from_unknown_model() {
    let sfmr = SfmrCamera {
        model: "UNKNOWN_MODEL".to_string(),
        width: 640,
        height: 480,
        per_image_adjustments: Vec::new(),
        rolling_shutter_scanlines: None,
        parameters: BTreeMap::new(),
    };
    let err = refusal(&sfmr);
    assert!(matches!(err, CameraParameterError::UnknownModel(ref name) if name == "UNKNOWN_MODEL"));
}

#[test]
fn try_from_missing_parameter() {
    let mut params = BTreeMap::new();
    params.insert("focal_length_x".to_string(), 500.0);
    // Missing focal_length_y, principal_point_x, principal_point_y
    let sfmr = SfmrCamera {
        model: "PINHOLE".to_string(),
        width: 640,
        height: 480,
        per_image_adjustments: Vec::new(),
        rolling_shutter_scanlines: None,
        parameters: params,
    };
    let err = refusal(&sfmr);
    assert!(matches!(
        err,
        CameraParameterError::MissingParameter {
            ref model,
            ref parameter,
        } if model == "PINHOLE" && parameter == "focal_length_y"
    ));
}

/// A key the model does not define is refused, for every model, rather than
/// dropped on read.
#[test]
fn try_from_refuses_a_parameter_the_model_does_not_define() {
    for cam in all_cameras() {
        let name = cam.model_name().to_string();
        let mut sfmr = SfmrCamera::from(&cam);
        sfmr.parameters.insert("not_a_parameter".to_string(), 0.0);
        let err = refusal(&sfmr);
        if cam.model.is_equirectangular() {
            // The panorama takes none, and has its own message.
            let parameter = "not_a_parameter".to_string();
            let expected = CameraParameterError::PanoramaParameter { parameter };
            assert_eq!(err.to_string(), expected.to_string());
            continue;
        }
        assert!(
            matches!(
                err,
                CameraParameterError::UnknownParameter {
                    ref model,
                    ref parameter,
                } if *model == name && parameter == "not_a_parameter"
            ),
            "'{name}': {err:?}"
        );
    }
    // A parameter of another model is not one this model defines.
    let mut sfmr = SfmrCamera::from(&pinhole());
    sfmr.parameters
        .insert("radial_distortion_k1".to_string(), 0.0);
    assert_eq!(
        refusal(&sfmr).to_string(),
        "unknown parameter 'radial_distortion_k1' for camera model 'PINHOLE'"
    );
}

/// No model takes a focal length that is not positive and finite, and the
/// message says which one it is and its value. A camera built from its
/// parameters is the only kind Python and the file readers make.
#[test]
fn try_from_refuses_a_focal_length_that_is_not_positive() {
    let mut tried = 0;
    for cam in all_cameras() {
        let stored = SfmrCamera::from(&cam);
        for name in stored
            .parameters
            .keys()
            .filter(|k| k.starts_with("focal_length"))
        {
            for bad in [0.0, -500.0, f64::NAN, f64::INFINITY] {
                let mut stored = stored.clone();
                stored.parameters.insert(name.clone(), bad);
                assert_eq!(
                    refusal(&stored).to_string(),
                    format!(
                        "invalid parameter '{name}' for camera model '{}': {bad} is not positive \
                         and finite",
                        cam.model_name()
                    )
                );
                tried += 1;
            }
        }
    }
    // Eight models with one focal length, seven with two and the panorama with
    // none.
    assert_eq!(tried, 4 * (8 + 2 * 7));
}

// -----------------------------------------------------------------------
// 10. RADIAL uses single focal length (matching COLMAP definition)
// -----------------------------------------------------------------------
//
// COLMAP's RADIAL model has a single focal length parameter, not two.
// Verify that intrinsic_matrix() correctly uses (f, f) for both fx and fy.

#[test]
fn radial_uses_single_focal_length() {
    let cam = radial();
    let k = cam.intrinsic_matrix();
    // fx and fy should both equal the single focal_length parameter
    assert_relative_eq!(k[(0, 0)], k[(1, 1)], epsilon = 1e-12);
    assert_relative_eq!(k[(0, 0)], 500.0);
}

// -----------------------------------------------------------------------
// CameraModel::model_name() delegates correctly
// -----------------------------------------------------------------------

#[test]
fn camera_model_model_name() {
    let cam = pinhole();
    assert_eq!(cam.model.model_name(), "PINHOLE");

    let cam = simple_pinhole();
    assert_eq!(cam.model.model_name(), "SIMPLE_PINHOLE");

    let cam = simple_radial();
    assert_eq!(cam.model.model_name(), "SIMPLE_RADIAL");

    let cam = radial();
    assert_eq!(cam.model.model_name(), "RADIAL");

    let cam = opencv();
    assert_eq!(cam.model.model_name(), "OPENCV");

    let cam = opencv_fisheye();
    assert_eq!(cam.model.model_name(), "OPENCV_FISHEYE");

    let cam = full_opencv();
    assert_eq!(cam.model.model_name(), "FULL_OPENCV");
}

// -----------------------------------------------------------------------
// Debug formatting includes type name, variant, and values
// -----------------------------------------------------------------------

#[test]
fn debug_formatting() {
    let cam = simple_pinhole();
    let debug_str = format!("{cam:?}");
    assert!(debug_str.contains("CameraIntrinsics"));
    assert!(debug_str.contains("SimplePinhole"));
    assert!(debug_str.contains("500"));
    assert!(debug_str.contains("640"));
    assert!(debug_str.contains("480"));
}

// -----------------------------------------------------------------------
// Error messages are human-readable
// -----------------------------------------------------------------------

#[test]
fn error_display_unknown_model() {
    let err = CameraParameterError::UnknownModel("FANCY".to_string());
    let msg = format!("{err}");
    assert_eq!(msg, "unknown camera model: FANCY");
}

#[test]
fn error_display_missing_parameter() {
    let err = CameraParameterError::MissingParameter {
        model: "PINHOLE".to_string(),
        parameter: "focal_length_x".to_string(),
    };
    let msg = format!("{err}");
    assert_eq!(
        msg,
        "missing parameter 'focal_length_x' for camera model 'PINHOLE'"
    );
}

#[test]
fn error_display_invalid_parameter() {
    let err = CameraParameterError::InvalidParameter {
        model: "SFMTOOL_FISHEYE".to_string(),
        parameter: "bspline_coeff_count".to_string(),
        value: 1.0,
        requirement: "0 or a whole number of at least 2",
    };
    let msg = format!("{err}");
    assert_eq!(
        msg,
        "invalid parameter 'bspline_coeff_count' for camera model 'SFMTOOL_FISHEYE': 1 is not 0 \
         or a whole number of at least 2"
    );
}

// -----------------------------------------------------------------------
// Dual-focal distortion models preserve separate fx, fy
// -----------------------------------------------------------------------

#[test]
fn focal_lengths_dual_focal_distortion_models() {
    for cam in [opencv(), opencv_fisheye(), fisheye(), full_opencv()] {
        let (fx, fy) = cam.focal_lengths();
        assert_relative_eq!(fx, 500.0);
        assert_relative_eq!(fy, 502.0);
    }
}

// -----------------------------------------------------------------------
// is_fisheye(): true for all fisheye variants, false for perspective models
// -----------------------------------------------------------------------

#[test]
fn is_fisheye_true_for_fisheye_models() {
    assert!(simple_fisheye().model.is_fisheye());
    assert!(fisheye().model.is_fisheye());
    assert!(sfmtool_fisheye().model.is_fisheye());
    assert!(simple_radial_fisheye().model.is_fisheye());
    assert!(radial_fisheye().model.is_fisheye());
    assert!(opencv_fisheye().model.is_fisheye());
    assert!(thin_prism_fisheye().model.is_fisheye());
    assert!(rad_tan_thin_prism_fisheye().model.is_fisheye());
}

#[test]
fn is_fisheye_false_for_perspective_models() {
    assert!(!pinhole().model.is_fisheye());
    assert!(!simple_pinhole().model.is_fisheye());
    assert!(!simple_radial().model.is_fisheye());
    assert!(!radial().model.is_fisheye());
    assert!(!opencv().model.is_fisheye());
    assert!(!full_opencv().model.is_fisheye());
    assert!(!equirectangular().model.is_fisheye());
    // The spline PINHOLE is a perspective model: same spline machinery as its
    // fisheye sibling, on the pinhole's radial coordinate.
    assert!(!sfmtool_pinhole().model.is_fisheye());
}

#[test]
fn is_equirectangular() {
    assert!(equirectangular().model.is_equirectangular());
    assert!(!pinhole().model.is_equirectangular());
    assert!(!opencv_fisheye().model.is_equirectangular());
}

#[test]
fn equirectangular_has_no_distortion() {
    assert!(!equirectangular().has_distortion());
}

// -----------------------------------------------------------------------
// has_distortion for new fisheye models
// -----------------------------------------------------------------------

#[test]
fn has_distortion_false_for_zero_coefficient_fisheye() {
    // OpenCVFisheye with all-zero coefficients should report no distortion
    let fe = CameraIntrinsics {
        model: CameraModel::OpenCVFisheye {
            focal_length_x: 500.0,
            focal_length_y: 502.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: 0.0,
            radial_distortion_k2: 0.0,
            radial_distortion_k3: 0.0,
            radial_distortion_k4: 0.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    assert!(!fe.has_distortion());
}

#[test]
fn has_distortion_true_for_distortion_fisheye_models() {
    assert!(simple_radial_fisheye().has_distortion());
    assert!(radial_fisheye().has_distortion());
    assert!(thin_prism_fisheye().has_distortion());
    assert!(rad_tan_thin_prism_fisheye().has_distortion());
}

// -----------------------------------------------------------------------
// SimpleFisheye classification: a fisheye with no distortion, and one
// of the two ray-path models carrying an analytic pixel Jacobian.
// -----------------------------------------------------------------------

#[test]
fn simple_fisheye_classification() {
    for (m, name) in [
        (simple_fisheye().model, "SIMPLE_FISHEYE"),
        (fisheye().model, "FISHEYE"),
    ] {
        assert_eq!(m.model_name(), name);
        assert!(m.is_fisheye());
        assert!(!m.is_equirectangular());
        assert!(m.needs_ray_path());
        // The `θ = r/f` map carries no distortion coefficients at all.
        assert!(!m.has_distortion());
        // …yet differentiates in closed form, as does the one-coefficient
        // `θ_d = θ·(1 + k1·θ²)` that extends it. The multi-coefficient fisheye
        // models and equirectangular do not.
        assert!(m.supports_pixel_jacobian());
    }
    assert!(simple_radial_fisheye().model.supports_pixel_jacobian());
    assert!(!radial_fisheye().model.supports_pixel_jacobian());
    assert!(!equirectangular().model.supports_pixel_jacobian());
    assert!(simple_pinhole().model.supports_pixel_jacobian());
}

// -----------------------------------------------------------------------
// SfmtoolFisheye: equidistant base + radial spline. Classification,
// variable-length serialization, and the gapped-spline error.
// -----------------------------------------------------------------------

#[test]
fn sfmtool_fisheye_classification() {
    let m = sfmtool_fisheye().model;
    assert_eq!(m.model_name(), "SFMTOOL_FISHEYE");
    assert!(m.is_fisheye());
    assert!(!m.is_equirectangular());
    assert!(m.needs_ray_path());
    // The radial spline counts as distortion when any coefficient is live…
    assert!(m.has_distortion());
    // …and the θ-map differentiates in closed form like the others.
    assert!(m.supports_pixel_jacobian());
}

#[test]
fn sfmtool_fisheye_zero_or_empty_bspline_has_no_distortion() {
    for bspline in [vec![], vec![0.0; 8]] {
        let m = CameraModel::SfmtoolFisheye {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_theta_max: 2.0,
            bspline,
        };
        assert!(!m.has_distortion());
        // Still classified by shape, not by coefficient values.
        assert!(m.is_fisheye());
        assert!(m.supports_pixel_jacobian());
    }
}

#[test]
fn sfmtool_fisheye_inactive_spline_has_no_distortion_however_live_the_coefficients() {
    // `has_distortion` must agree with what the kernels actually run. They
    // short-circuit an INACTIVE spline — one below the cubic minimum, or one
    // whose domain end is not positive and finite — to the exact equidistant
    // arithmetic, so neither shape distorts anything.
    let live = vec![-0.001, -0.004, -0.01, -0.02, -0.03, -0.05, -0.07, -0.09];
    let cases: Vec<(f64, Vec<f64>)> = vec![
        // One coefficient is below the cubic minimum: no spline to evaluate.
        (2.0, vec![0.4]),
        // Live coefficients, degenerate domain end.
        (0.0, live.clone()),
        (-1.0, live.clone()),
        (f64::INFINITY, live.clone()),
        (f64::NEG_INFINITY, live.clone()),
        (f64::NAN, live.clone()),
    ];
    for (bspline_theta_max, bspline) in cases {
        let m = CameraModel::SfmtoolFisheye {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_theta_max,
            bspline,
        };
        assert!(
            !m.has_distortion(),
            "θ_max = {bspline_theta_max} reported distortion"
        );
        // Still classified by shape, not by coefficient values.
        assert!(m.is_fisheye());
        assert!(m.supports_pixel_jacobian());
    }
    // A real spline on a real domain still reports distortion.
    assert!(CameraModel::SfmtoolFisheye {
        focal_length: 500.0,
        principal_point_x: 320.0,
        principal_point_y: 240.0,
        bspline_theta_max: 2.0,
        bspline: live,
    }
    .has_distortion());
}

#[test]
fn sfmtool_fisheye_serializes_the_bspline_as_indexed_parameters() {
    let cam = sfmtool_fisheye();
    let stored = SfmrCamera::from(&cam);
    assert_eq!(stored.model, "SFMTOOL_FISHEYE");
    // The five-parameter head plus one key per coefficient.
    assert_eq!(stored.parameters.len(), 5 + 8);
    assert_eq!(stored.parameters["bspline_theta_max"], 2.0);
    assert_eq!(stored.parameters["bspline_coeff_count"], 8.0);
    assert_eq!(stored.parameters["bspline_c0"], -0.001);
    assert_eq!(stored.parameters["bspline_c7"], -0.09);
    // Round trip through the on-disk representation, all 8 coefficients.
    assert_eq!(CameraIntrinsics::try_from(&stored).unwrap(), cam);
}

#[test]
fn sfmtool_fisheye_empty_bspline_round_trips() {
    let cam = CameraIntrinsics {
        model: CameraModel::SfmtoolFisheye {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_theta_max: 2.0,
            bspline: vec![],
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    let stored = SfmrCamera::from(&cam);
    // The declared length carries the empty spline; no coefficient keys.
    assert_eq!(stored.parameters["bspline_coeff_count"], 0.0);
    assert!(!stored.parameters.keys().any(|k| k
        .strip_prefix("bspline_c")
        .is_some_and(|i| i.parse::<usize>().is_ok())));
    assert_eq!(CameraIntrinsics::try_from(&stored).unwrap(), cam);
}

#[test]
fn sfmtool_fisheye_gapped_bspline_is_a_missing_parameter() {
    // bspline_c1 is absent while bspline_c2 exists under a declared length of
    // four: the read must report the hole rather than silently truncating or
    // skipping it.
    let mut stored = SfmrCamera::from(&sfmtool_fisheye());
    stored.parameters.clear();
    stored.parameters.insert("focal_length".to_string(), 500.0);
    stored
        .parameters
        .insert("principal_point_x".to_string(), 320.0);
    stored
        .parameters
        .insert("principal_point_y".to_string(), 240.0);
    stored
        .parameters
        .insert("bspline_theta_max".to_string(), 2.0);
    stored
        .parameters
        .insert("bspline_coeff_count".to_string(), 4.0);
    stored.parameters.insert("bspline_c0".to_string(), -0.001);
    stored.parameters.insert("bspline_c2".to_string(), -0.01);
    stored.parameters.insert("bspline_c3".to_string(), -0.02);
    let err = refusal(&stored);
    assert!(matches!(
        err,
        CameraParameterError::MissingParameter {
            ref model,
            ref parameter,
        } if model == "SFMTOOL_FISHEYE" && parameter == "bspline_c1"
    ));
}

#[test]
fn sfmtool_fisheye_missing_theta_max_is_a_missing_parameter() {
    let mut stored = SfmrCamera::from(&sfmtool_fisheye());
    stored.parameters.remove("bspline_theta_max");
    let err = refusal(&stored);
    assert!(matches!(
        err,
        CameraParameterError::MissingParameter { ref parameter, .. }
            if parameter == "bspline_theta_max"
    ));
}

#[test]
fn sfmtool_fisheye_missing_coeff_count_is_a_missing_parameter() {
    // Without the declared length there is no spline to read: the key count
    // is deliberately NOT a fallback.
    let mut stored = SfmrCamera::from(&sfmtool_fisheye());
    stored.parameters.remove("bspline_coeff_count");
    let err = refusal(&stored);
    assert!(matches!(
        err,
        CameraParameterError::MissingParameter {
            ref model,
            ref parameter,
        } if model == "SFMTOOL_FISHEYE" && parameter == "bspline_coeff_count"
    ));
}

#[test]
fn sfmtool_fisheye_non_integer_coeff_count_is_an_invalid_parameter() {
    // A count must be a finite non-negative integer; each of these is stored
    // as an f64 that is not one.
    for bad in [2.5, -1.0, f64::NAN, f64::INFINITY] {
        let mut stored = SfmrCamera::from(&sfmtool_fisheye());
        stored
            .parameters
            .insert("bspline_coeff_count".to_string(), bad);
        let err = refusal(&stored);
        assert!(
            matches!(
                err,
                CameraParameterError::InvalidParameter {
                    ref model,
                    ref parameter,
                    ..
                } if model == "SFMTOOL_FISHEYE" && parameter == "bspline_coeff_count"
            ),
            "bspline_coeff_count = {bad} was accepted: {err}"
        );
    }
}

#[test]
fn sfmtool_fisheye_single_coefficient_count_is_an_invalid_parameter() {
    // A clamped cubic basis needs at least two coefficients. Zero is the
    // empty spline and stays valid; exactly one is a length the model does not
    // define, and reading it as the identity would hide a corrupt file.
    let mut stored = SfmrCamera::from(&sfmtool_fisheye());
    stored.parameters.retain(|k, _| {
        !k.strip_prefix("bspline_c")
            .is_some_and(|i| i.parse::<usize>().is_ok())
    });
    stored
        .parameters
        .insert("bspline_coeff_count".to_string(), 1.0);
    stored.parameters.insert("bspline_c0".to_string(), -0.001);
    let err = refusal(&stored);
    assert!(
        matches!(
            err,
            CameraParameterError::InvalidParameter {
                ref model,
                ref parameter,
                ..
            } if model == "SFMTOOL_FISHEYE" && parameter == "bspline_coeff_count"
        ),
        "a one-coefficient spline was accepted: {err}"
    );
}

#[test]
fn sfmtool_fisheye_degenerate_theta_max_is_an_invalid_parameter() {
    // The domain end must be a real interval. Zero and negative leave the
    // basis nothing to live on; `±∞` and NaN are not a domain at all.
    for bad in [0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let mut stored = SfmrCamera::from(&sfmtool_fisheye());
        stored
            .parameters
            .insert("bspline_theta_max".to_string(), bad);
        let err = refusal(&stored);
        assert!(
            matches!(
                err,
                CameraParameterError::InvalidParameter {
                    ref model,
                    ref parameter,
                    ..
                } if model == "SFMTOOL_FISHEYE" && parameter == "bspline_theta_max"
            ),
            "bspline_theta_max = {bad} was accepted: {err}"
        );
    }
}

#[test]
fn sfmtool_fisheye_coefficient_beyond_the_declared_length_is_an_unknown_parameter() {
    // Eight coefficients declared, nine present: the extra key is named,
    // rather than read as a ninth coefficient.
    let mut stored = SfmrCamera::from(&sfmtool_fisheye());
    stored.parameters.insert("bspline_c8".to_string(), -0.11);
    let err = refusal(&stored);
    assert!(matches!(
        err,
        CameraParameterError::UnknownParameter {
            ref model,
            ref parameter,
        } if model == "SFMTOOL_FISHEYE" && parameter == "bspline_c8"
    ));
}

#[test]
fn sfmtool_fisheye_non_canonical_coefficient_key_is_an_unknown_parameter() {
    // An index spelled differently from the writer's `bspline_c{i}` names an
    // in-range coefficient but is not the key it was read from, so it is a
    // stray rather than a silently ignored duplicate.
    for key in ["bspline_c01", "bspline_c+1"] {
        let mut stored = SfmrCamera::from(&sfmtool_fisheye());
        stored.parameters.insert(key.to_string(), -0.11);
        let err = refusal(&stored);
        assert!(
            matches!(
                err,
                CameraParameterError::UnknownParameter {
                    ref model,
                    ref parameter,
                } if model == "SFMTOOL_FISHEYE" && parameter == key
            ),
            "{key} was accepted: {err}"
        );
    }
}

// -----------------------------------------------------------------------
// SfmtoolPinhole: pinhole base + radial spline. The same variable-length
// serialization as its fisheye sibling under `bspline_rho_max`, and the
// classification of a perspective model.
// -----------------------------------------------------------------------

#[test]
fn sfmtool_pinhole_classification() {
    let m = sfmtool_pinhole().model;
    assert_eq!(m.model_name(), "SFMTOOL_PINHOLE");
    // Perspective, not fisheye: the map has a perspective divide and its
    // domain is the half space in front of the camera.
    assert!(!m.is_fisheye());
    assert!(!m.is_equirectangular());
    assert!(!m.needs_ray_path());
    assert!(m.has_distortion());
    // The spline enters the perspective family's radial factor, so the
    // analytic pixel Jacobian is the family's.
    assert!(m.supports_pixel_jacobian());
}

#[test]
fn sfmtool_pinhole_zero_or_empty_bspline_has_no_distortion() {
    for bspline in [vec![], vec![0.0; 8]] {
        let m = CameraModel::SfmtoolPinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_rho_max: 0.9,
            bspline,
        };
        assert!(!m.has_distortion());
        // Still classified by shape, not by coefficient values.
        assert!(!m.is_fisheye());
        assert!(m.supports_pixel_jacobian());
    }
}

#[test]
fn sfmtool_pinhole_inactive_spline_has_no_distortion_however_live_the_coefficients() {
    // `has_distortion` must agree with what the kernels actually run: an
    // INACTIVE spline — one below the cubic minimum, or one whose domain end
    // is not positive and finite — short-circuits to the exact pinhole
    // arithmetic, so neither shape distorts anything.
    let live = vec![
        0.0008, 0.0031, 0.0075, 0.0142, 0.0236, 0.0361, 0.052, 0.0718,
    ];
    let cases: Vec<(f64, Vec<f64>)> = vec![
        (0.9, vec![0.4]),
        (0.0, live.clone()),
        (-1.0, live.clone()),
        (f64::INFINITY, live.clone()),
        (f64::NEG_INFINITY, live.clone()),
        (f64::NAN, live.clone()),
    ];
    for (bspline_rho_max, bspline) in cases {
        let m = CameraModel::SfmtoolPinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_rho_max,
            bspline,
        };
        assert!(
            !m.has_distortion(),
            "ρ_max = {bspline_rho_max} reported distortion"
        );
        assert!(!m.is_fisheye());
        assert!(m.supports_pixel_jacobian());
    }
    assert!(CameraModel::SfmtoolPinhole {
        focal_length: 500.0,
        principal_point_x: 320.0,
        principal_point_y: 240.0,
        bspline_rho_max: 0.9,
        bspline: live,
    }
    .has_distortion());
}

#[test]
fn sfmtool_pinhole_serializes_the_bspline_as_indexed_parameters() {
    let cam = sfmtool_pinhole();
    let stored = SfmrCamera::from(&cam);
    assert_eq!(stored.model, "SFMTOOL_PINHOLE");
    // The five-parameter head plus one key per coefficient.
    assert_eq!(stored.parameters.len(), 5 + 8);
    assert_eq!(stored.parameters["bspline_rho_max"], 0.9);
    assert_eq!(stored.parameters["bspline_coeff_count"], 8.0);
    assert_eq!(stored.parameters["bspline_c0"], 0.0008);
    assert_eq!(stored.parameters["bspline_c7"], 0.0718);
    // The domain end is named per model: the fisheye's key is absent.
    assert!(!stored.parameters.contains_key("bspline_theta_max"));
    assert_eq!(CameraIntrinsics::try_from(&stored).unwrap(), cam);
}

#[test]
fn sfmtool_pinhole_empty_bspline_round_trips() {
    let cam = CameraIntrinsics {
        model: CameraModel::SfmtoolPinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_rho_max: 0.9,
            bspline: vec![],
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    let stored = SfmrCamera::from(&cam);
    assert_eq!(stored.parameters["bspline_coeff_count"], 0.0);
    assert!(!stored.parameters.keys().any(|k| k
        .strip_prefix("bspline_c")
        .is_some_and(|i| i.parse::<usize>().is_ok())));
    assert_eq!(CameraIntrinsics::try_from(&stored).unwrap(), cam);
}

#[test]
fn sfmtool_pinhole_gapped_bspline_is_a_missing_parameter() {
    let mut stored = SfmrCamera::from(&sfmtool_pinhole());
    stored.parameters.clear();
    stored.parameters.insert("focal_length".to_string(), 500.0);
    stored
        .parameters
        .insert("principal_point_x".to_string(), 320.0);
    stored
        .parameters
        .insert("principal_point_y".to_string(), 240.0);
    stored.parameters.insert("bspline_rho_max".to_string(), 0.9);
    stored
        .parameters
        .insert("bspline_coeff_count".to_string(), 4.0);
    stored.parameters.insert("bspline_c0".to_string(), 0.0008);
    stored.parameters.insert("bspline_c2".to_string(), 0.0075);
    stored.parameters.insert("bspline_c3".to_string(), 0.0142);
    let err = refusal(&stored);
    assert!(matches!(
        err,
        CameraParameterError::MissingParameter {
            ref model,
            ref parameter,
        } if model == "SFMTOOL_PINHOLE" && parameter == "bspline_c1"
    ));
}

#[test]
fn sfmtool_pinhole_missing_rho_max_is_a_missing_parameter() {
    let mut stored = SfmrCamera::from(&sfmtool_pinhole());
    stored.parameters.remove("bspline_rho_max");
    let err = refusal(&stored);
    assert!(matches!(
        err,
        CameraParameterError::MissingParameter { ref parameter, .. }
            if parameter == "bspline_rho_max"
    ));
}

#[test]
fn sfmtool_pinhole_missing_coeff_count_is_a_missing_parameter() {
    let mut stored = SfmrCamera::from(&sfmtool_pinhole());
    stored.parameters.remove("bspline_coeff_count");
    let err = refusal(&stored);
    assert!(matches!(
        err,
        CameraParameterError::MissingParameter {
            ref model,
            ref parameter,
        } if model == "SFMTOOL_PINHOLE" && parameter == "bspline_coeff_count"
    ));
}

#[test]
fn sfmtool_pinhole_non_integer_coeff_count_is_an_invalid_parameter() {
    for bad in [2.5, -1.0, f64::NAN, f64::INFINITY] {
        let mut stored = SfmrCamera::from(&sfmtool_pinhole());
        stored
            .parameters
            .insert("bspline_coeff_count".to_string(), bad);
        let err = refusal(&stored);
        assert!(
            matches!(
                err,
                CameraParameterError::InvalidParameter {
                    ref model,
                    ref parameter,
                    ..
                } if model == "SFMTOOL_PINHOLE" && parameter == "bspline_coeff_count"
            ),
            "bspline_coeff_count = {bad} was accepted: {err}"
        );
    }
}

#[test]
fn sfmtool_pinhole_single_coefficient_count_is_an_invalid_parameter() {
    let mut stored = SfmrCamera::from(&sfmtool_pinhole());
    stored.parameters.retain(|k, _| {
        !k.strip_prefix("bspline_c")
            .is_some_and(|i| i.parse::<usize>().is_ok())
    });
    stored
        .parameters
        .insert("bspline_coeff_count".to_string(), 1.0);
    stored.parameters.insert("bspline_c0".to_string(), 0.0008);
    let err = refusal(&stored);
    assert!(
        matches!(
            err,
            CameraParameterError::InvalidParameter {
                ref model,
                ref parameter,
                ..
            } if model == "SFMTOOL_PINHOLE" && parameter == "bspline_coeff_count"
        ),
        "a one-coefficient spline was accepted: {err}"
    );
}

#[test]
fn sfmtool_pinhole_degenerate_rho_max_is_an_invalid_parameter() {
    for bad in [0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let mut stored = SfmrCamera::from(&sfmtool_pinhole());
        stored.parameters.insert("bspline_rho_max".to_string(), bad);
        let err = refusal(&stored);
        assert!(
            matches!(
                err,
                CameraParameterError::InvalidParameter {
                    ref model,
                    ref parameter,
                    ..
                } if model == "SFMTOOL_PINHOLE" && parameter == "bspline_rho_max"
            ),
            "bspline_rho_max = {bad} was accepted: {err}"
        );
    }
}

#[test]
fn sfmtool_pinhole_coefficient_beyond_the_declared_length_is_an_unknown_parameter() {
    let mut stored = SfmrCamera::from(&sfmtool_pinhole());
    stored.parameters.insert("bspline_c8".to_string(), 0.09);
    let err = refusal(&stored);
    assert!(matches!(
        err,
        CameraParameterError::UnknownParameter {
            ref model,
            ref parameter,
        } if model == "SFMTOOL_PINHOLE" && parameter == "bspline_c8"
    ));
}

#[test]
fn radial_spline_reports_the_models_radial_coordinate() {
    use crate::camera::intrinsics::SplineRadial;
    let fisheye = sfmtool_fisheye();
    let (coeffs, d_max, radial) = fisheye.model.radial_spline().unwrap();
    assert_eq!(coeffs.len(), 8);
    assert_eq!(d_max, 2.0);
    assert_eq!(radial, SplineRadial::IncidenceAngle);
    let pinhole = sfmtool_pinhole();
    let (coeffs, d_max, radial) = pinhole.model.radial_spline().unwrap();
    assert_eq!(coeffs.len(), 8);
    assert_eq!(d_max, 0.9);
    assert_eq!(radial, SplineRadial::ImagePlaneRadius);
    // Every other model carries no spline.
    for cam in all_cameras() {
        let spline = cam.model.radial_spline();
        assert_eq!(
            spline.is_some(),
            matches!(
                cam.model,
                CameraModel::SfmtoolFisheye { .. } | CameraModel::SfmtoolPinhole { .. }
            ),
            "{} reported the wrong spline presence",
            cam.model_name()
        );
    }
}

#[test]
fn simple_fisheye_has_simple_pinhole_parameter_list() {
    let cam = simple_fisheye();
    let stored = SfmrCamera::from(&cam);
    assert_eq!(stored.model, "SIMPLE_FISHEYE");
    let names: Vec<&str> = stored.parameters.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        ["focal_length", "principal_point_x", "principal_point_y"]
    );
    assert_eq!(cam.focal_lengths(), (500.0, 500.0));
    assert_eq!(cam.principal_point(), (320.0, 240.0));
    // Round trip through the on-disk representation.
    assert_eq!(CameraIntrinsics::try_from(&stored).unwrap(), cam);
}

// -----------------------------------------------------------------------
// CameraModel::parameter_names — declaration order, which a BTreeMap loses
// -----------------------------------------------------------------------

/// Every name the wire format writes is named, and nothing else is.
///
/// The property that keeps a parameter table from silently dropping a row when
/// a model gains a parameter — and, for the two spline models, the only thing
/// tying `spline_parameter_names`' string literals to the ones their arms of
/// `From<&CameraIntrinsics> for SfmrCamera` write.
#[test]
fn parameter_names_are_a_permutation_of_the_written_keys() {
    for cam in all_cameras() {
        let name = cam.model_name();
        let mut named: Vec<String> = cam
            .model
            .parameter_names()
            .into_iter()
            .map(|n| n.into_owned())
            .collect();
        let written: Vec<String> = SfmrCamera::from(&cam).parameters.into_keys().collect();

        assert_eq!(
            named.len(),
            written.len(),
            "'{name}' names {} parameters but writes {}",
            named.len(),
            written.len()
        );
        named.sort();
        assert_eq!(
            named, written,
            "'{name}' names a different set of parameters than it writes"
        );
    }
}

/// Declaration order, not the lexicographic order the map hands back.
#[test]
fn parameter_names_are_in_declaration_order() {
    let names = opencv().model.parameter_names();
    assert_eq!(
        names,
        [
            "focal_length_x",
            "focal_length_y",
            "principal_point_x",
            "principal_point_y",
            "radial_distortion_k1",
            "radial_distortion_k2",
            "tangential_distortion_p1",
            "tangential_distortion_p2",
        ]
    );
    // OPENCV's declaration order happens to coincide with its map order.
    // FULL_OPENCV's does not: the two tangential terms are declared between
    // `k2` and `k3`, and sorting moves them past `k6`. That interleaving is
    // the whole reason this accessor exists.
    let names = full_opencv().model.parameter_names();
    assert_eq!(names[6], "tangential_distortion_p1");
    assert_eq!(names[8], "radial_distortion_k3");
    let written: Vec<String> = SfmrCamera::from(&full_opencv())
        .parameters
        .into_keys()
        .collect();
    assert_ne!(names, written[..]);
}

/// `FIXED_ARITY_CAMERA_MODELS` holds every fixed-arity model once, with the
/// names a camera of it gives, and no custom model.
#[test]
fn fixed_arity_camera_models_list_each_fixed_arity_model_with_its_names() {
    let custom = ["SFMTOOL_FISHEYE", "SFMTOOL_PINHOLE"];
    assert_eq!(FIXED_ARITY_CAMERA_MODELS.len(), MODEL_COUNT - custom.len());
    for cam in all_cameras() {
        let name = cam.model_name();
        let listed = FIXED_ARITY_CAMERA_MODELS
            .iter()
            .filter(|(model, _)| *model == name)
            .collect::<Vec<_>>();
        if custom.contains(&name) {
            assert!(listed.is_empty(), "custom model '{name}' is listed");
            continue;
        }
        assert_eq!(listed.len(), 1, "'{name}' is listed {} times", listed.len());
        assert_eq!(
            cam.model.parameter_names(),
            listed[0].1,
            "'{name}' is listed with other names than a camera of it gives"
        );
    }
}

/// A spline model names its coefficients in **index** order, after the named
/// parameters and its domain end.
#[test]
fn spline_parameter_names_are_ordered_by_coefficient_index() {
    let cam = CameraIntrinsics {
        model: CameraModel::SfmtoolFisheye {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_theta_max: 2.0,
            // Eleven coefficients, so that `bspline_c10` exists and sorts
            // before `bspline_c2` lexicographically.
            bspline: vec![-0.001; 11],
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    let names = cam.model.parameter_names();
    assert_eq!(
        names[..5],
        [
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            "bspline_theta_max",
            "bspline_coeff_count",
        ]
    );
    assert_eq!(names[5], "bspline_c0");
    assert_eq!(names[14], "bspline_c9");
    assert_eq!(names[15], "bspline_c10");

    // What the map would have given instead.
    let written: Vec<String> = SfmrCamera::from(&cam).parameters.into_keys().collect();
    let c10 = written.iter().position(|k| k == "bspline_c10").unwrap();
    let c2 = written.iter().position(|k| k == "bspline_c2").unwrap();
    assert!(c10 < c2, "the map is not in lexicographic order after all");

    // The pinhole spline differs only in the name of its domain end.
    let pinhole = CameraIntrinsics {
        model: CameraModel::SfmtoolPinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_rho_max: 0.9,
            bspline: vec![0.001; 11],
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    assert_eq!(pinhole.model.parameter_names()[3], "bspline_rho_max");
}

/// An empty spline names no coefficients — and still names the count, which is
/// written as zero.
#[test]
fn parameter_names_of_an_inactive_spline_stop_at_the_count() {
    let cam = CameraIntrinsics {
        model: CameraModel::SfmtoolPinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_rho_max: 0.9,
            bspline: Vec::new(),
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    assert_eq!(
        cam.model.parameter_names(),
        [
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            "bspline_rho_max",
            "bspline_coeff_count",
        ]
    );
}

// -----------------------------------------------------------------------
// CameraIntrinsics::parameters and CameraModel::beta_note
// -----------------------------------------------------------------------

/// The values a table shows come from the same conversion the file does, in
/// the order the registry declares — so a table cannot show a stale value or
/// lose a row the wire format writes.
#[test]
fn parameters_pair_every_declared_name_with_its_written_value() {
    for cam in all_cameras() {
        let name = cam.model_name();
        let wire = SfmrCamera::from(&cam);
        let pairs = cam.parameters();

        assert_eq!(
            pairs.len(),
            wire.parameters.len(),
            "'{name}' tabulates {} parameters but writes {}",
            pairs.len(),
            wire.parameters.len()
        );
        let names: Vec<&str> = pairs.iter().map(|(n, _)| n.as_ref()).collect();
        let declared: Vec<String> = cam
            .model
            .parameter_names()
            .into_iter()
            .map(|n| n.into_owned())
            .collect();
        assert_eq!(names, declared, "'{name}' tabulates out of declared order");
        for (key, value) in &pairs {
            assert_eq!(
                wire.parameters.get(key.as_ref()),
                Some(value),
                "'{name}' tabulates {key} as a value the file does not carry"
            );
        }
    }
}

/// Exactly the two spline models are flagged beta, and they share one note.
///
/// Asserted over the whole corpus rather than on the two: what would go wrong
/// silently is a *settled* model acquiring the flag, or a third beta model
/// arriving with its own wording.
#[test]
fn only_the_spline_models_are_flagged_beta() {
    let beta: Vec<&str> = all_cameras()
        .iter()
        .filter(|cam| cam.model.beta_note().is_some())
        .map(|cam| cam.model_name())
        .collect();
    assert_eq!(beta, ["SFMTOOL_FISHEYE", "SFMTOOL_PINHOLE"]);

    let notes: Vec<&str> = all_cameras()
        .iter()
        .filter_map(|cam| cam.model.beta_note())
        .collect();
    assert_eq!(notes[0], notes[1], "the two beta notes have drifted apart");
    assert!(notes[0].starts_with("Beta:"));
}

/// `with_focal` moves the focal on every model with a single focal and leaves
/// a model with two focals unchanged.
#[test]
fn with_focal_moves_only_a_single_focal() {
    for cam in all_cameras() {
        let name = cam.model_name();
        let (fx, fy) = cam.focal_lengths();
        let single_focal = !matches!(
            cam.model,
            CameraModel::Pinhole { .. }
                | CameraModel::OpenCV { .. }
                | CameraModel::OpenCVFisheye { .. }
                | CameraModel::Fisheye { .. }
                | CameraModel::ThinPrismFisheye { .. }
                | CameraModel::RadTanThinPrismFisheye { .. }
                | CameraModel::FullOpenCV { .. }
                | CameraModel::Equirectangular
        );
        if single_focal {
            assert_eq!(fx, fy, "{name}");
        }

        let moved = cam.with_focal(fx * 1.5);
        if single_focal {
            assert_eq!(moved.focal_lengths(), (fx * 1.5, fx * 1.5), "{name}");
            // Nothing but the focal moved.
            assert_eq!(moved.with_focal(fx), cam, "{name}");
        } else {
            assert_eq!(moved, cam, "{name}");
        }
    }
}

/// `scaled` gives a camera whose pixel `scale · (u, v)` has the ray the
/// original's pixel `(u, v)` has, on every model, at the size it is given.
#[test]
fn scaled_maps_each_scaled_pixel_to_the_same_ray() {
    for cam in all_cameras() {
        let name = cam.model_name();
        let scale = 0.5;
        let (w, h) = (cam.width / 2, cam.height / 2);
        let small = cam.scaled(scale, w, h);
        assert_eq!((small.width, small.height), (w, h), "{name}");
        let (cx, cy) = cam.principal_point();
        for (du, dv) in [(0.0, 0.0), (40.0, -25.0), (-60.0, 30.0)] {
            let (u, v) = (cx + du, cy + dv);
            let a = cam.pixel_to_ray(u, v).unwrap();
            let b = small.pixel_to_ray(u * scale, v * scale).unwrap();
            for k in 0..3 {
                assert!(
                    (a[k] - b[k]).abs() < 1e-9,
                    "{name} at ({u}, {v}): {a:?} vs {b:?}"
                );
            }
        }
        // A scale of 1 gives the camera back exactly.
        assert_eq!(cam.scaled(1.0, cam.width, cam.height), cam, "{name}");
    }
}

// -----------------------------------------------------------------------
// Per-image radial correction and rolling-shutter rates
// -----------------------------------------------------------------------

/// `Δδ(ρ) = e_0·B0 + e_1·B1` written out from its closed form: `B0 = 3τ²(1 − τ)`
/// and `B1 = τ³` with `τ = ρ/ρ_max` on the domain, and the end tangent
/// `e_1 + 3(e_1 − e_0)·(ρ − ρ_max)/ρ_max` past it.
fn two_coefficient_correction(e: [f64; 2], rho_max: f64, rho: f64) -> f64 {
    if rho <= rho_max {
        let t = rho / rho_max;
        e[0] * 3.0 * t * t * (1.0 - t) + e[1] * t * t * t
    } else {
        e[1] + 3.0 * (e[1] - e[0]) * (rho - rho_max) / rho_max
    }
}

fn sfmtool_pinhole_with(bspline: Vec<f64>) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SfmtoolPinhole {
            focal_length: 800.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_rho_max: 0.7,
            bspline,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

fn spline_of(camera: &CameraIntrinsics) -> (&[f64], f64) {
    let CameraModel::SfmtoolPinhole {
        bspline,
        bspline_rho_max,
        ..
    } = &camera.model
    else {
        panic!("not SFMTOOL_PINHOLE")
    };
    (bspline, *bspline_rho_max)
}

#[test]
fn knot_insertion_writes_the_correction_in_the_cameras_basis() {
    use crate::camera::distortion::bspline::{delta, radial_bspline_insertion};
    let e = [0.013, -0.021];
    for n in [2usize, 3, 4, 5, 8, 13] {
        let k = radial_bspline_insertion(n);
        if n == 2 {
            assert_eq!(k, vec![[1.0, 0.0], [0.0, 1.0]]);
        }
        let c: Vec<f64> = (0..n).map(|i| -0.004 * (i as f64 + 1.0)).collect();
        let camera = sfmtool_pinhole_with(c.clone());
        let image = camera.with_adjustment(
            &IntrinsicAdjustment {
                radial_bspline: e,
                ..Default::default()
            },
            None,
        );
        let (corrected, rho_max) = spline_of(&image);
        assert_eq!(corrected.len(), n);
        for s in 0..=300 {
            // On the domain and well past its end, on the linear tail.
            let rho = 1.6 * rho_max * s as f64 / 300.0;
            let expected = delta(&c, rho_max, rho) + two_coefficient_correction(e, rho_max, rho);
            let got = delta(corrected, rho_max, rho);
            assert!(
                (got - expected).abs() < 1e-15,
                "N = {n}, rho = {rho}: {got} against {expected}"
            );
        }
    }
}

#[test]
fn a_radial_correction_on_an_empty_spline_is_the_two_coefficient_spline() {
    let e = [0.01, 0.02];
    let image = sfmtool_pinhole_with(Vec::new()).with_adjustment(
        &IntrinsicAdjustment {
            radial_bspline: e,
            ..Default::default()
        },
        None,
    );
    assert_eq!(spline_of(&image).0, &e[..]);
}

#[test]
fn an_adjustment_is_zero_only_when_all_four_parts_are() {
    assert!(IntrinsicAdjustment::default().is_zero());
    for adjustment in [
        IntrinsicAdjustment {
            focal: 1e-9,
            ..Default::default()
        },
        IntrinsicAdjustment {
            principal_point: [0.0, 1e-9],
            ..Default::default()
        },
        IntrinsicAdjustment {
            radial_bspline: [1e-9, 0.0],
            ..Default::default()
        },
        IntrinsicAdjustment {
            rolling_shutter: [0.0, 0.0, 1e-9],
            ..Default::default()
        },
    ] {
        assert!(!adjustment.is_zero(), "{adjustment:?}");
    }
}

#[test]
fn rates_are_set_on_the_scanlines_and_a_camera_that_cannot_take_them_is_refused() {
    let rates = IntrinsicAdjustment {
        rolling_shutter: [1e-3, -2e-3, 5e-4],
        ..Default::default()
    };
    let image = sfmtool_pinhole_with(vec![0.0; 4])
        .with_adjustment(&rates, Some(RollingShutterScanlines::Columns));
    assert_eq!(
        image.rolling_shutter,
        Some(RollingShutter {
            scanlines: RollingShutterScanlines::Columns,
            rates: [1e-3, -2e-3, 5e-4],
        })
    );
    // An image with rates is not its camera.
    assert_ne!(image, sfmtool_pinhole_with(vec![0.0; 4]));

    let refusals = [
        (
            simple_pinhole(),
            rates,
            Some(RollingShutterScanlines::Rows),
            "SFMTOOL_PINHOLE",
        ),
        (sfmtool_pinhole_with(vec![0.0; 4]), rates, None, "scanlines"),
        (
            sfmtool_pinhole_with(vec![0.0; 4]),
            IntrinsicAdjustment {
                rolling_shutter: [1e-3, f64::NAN, 0.0],
                ..Default::default()
            },
            Some(RollingShutterScanlines::Rows),
            "not finite",
        ),
        (
            sfmtool_pinhole_with(vec![0.0; 4]),
            IntrinsicAdjustment {
                radial_bspline: [f64::INFINITY, 0.0],
                ..Default::default()
            },
            None,
            "not finite",
        ),
        (
            simple_pinhole(),
            IntrinsicAdjustment {
                radial_bspline: [0.01, 0.0],
                ..Default::default()
            },
            None,
            "SFMTOOL_PINHOLE",
        ),
        (
            sfmtool_pinhole_with(vec![0.01]),
            IntrinsicAdjustment {
                radial_bspline: [0.01, 0.0],
                ..Default::default()
            },
            None,
            "two coefficients",
        ),
    ];
    for (camera, adjustment, scanlines, needle) in refusals {
        let err = camera
            .check_adjustment(&adjustment, scanlines)
            .expect_err("refused");
        assert!(err.contains(needle), "{err}");
        let panic = std::panic::catch_unwind(|| camera.with_adjustment(&adjustment, scanlines));
        assert!(panic.is_err());
    }
    let mut degenerate = sfmtool_pinhole_with(vec![0.0; 4]);
    if let CameraModel::SfmtoolPinhole {
        bspline_rho_max, ..
    } = &mut degenerate.model
    {
        *bspline_rho_max = 0.0;
    }
    let err = degenerate
        .check_adjustment(
            &IntrinsicAdjustment {
                radial_bspline: [0.01, 0.0],
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
    assert!(err.contains("bspline_rho_max"), "{err}");
}

#[test]
fn a_camera_entry_carries_no_rolling_shutter() {
    let image = sfmtool_pinhole_with(vec![0.0; 4]).with_adjustment(
        &IntrinsicAdjustment {
            rolling_shutter: [1e-3, 0.0, 0.0],
            ..Default::default()
        },
        Some(RollingShutterScanlines::Rows),
    );
    let entry = SfmrCamera::from(&image);
    assert_eq!(entry.rolling_shutter_scanlines, None);
    let back = CameraIntrinsics::try_from(&entry).unwrap();
    assert_eq!(back.rolling_shutter, None);
}

#[test]
fn a_rolling_shutter_set_directly_is_checked() {
    let mut camera = simple_pinhole();
    assert_eq!(camera.check_rolling_shutter(), Ok(()));
    // Zero rates on any model project as none.
    camera.rolling_shutter = Some(RollingShutter {
        scanlines: RollingShutterScanlines::Rows,
        rates: [0.0; 3],
    });
    assert_eq!(camera.check_rolling_shutter(), Ok(()));
    camera.rolling_shutter = Some(RollingShutter {
        scanlines: RollingShutterScanlines::Rows,
        rates: [1e-3, 0.0, 0.0],
    });
    assert!(camera
        .check_rolling_shutter()
        .unwrap_err()
        .contains("SFMTOOL_PINHOLE"));
    let mut pinhole = sfmtool_pinhole_with(vec![0.0; 4]);
    pinhole.rolling_shutter = Some(RollingShutter {
        scanlines: RollingShutterScanlines::Columns,
        rates: [1e-3, 0.0, 0.0],
    });
    assert_eq!(pinhole.check_rolling_shutter(), Ok(()));
    pinhole.rolling_shutter = Some(RollingShutter {
        scanlines: RollingShutterScanlines::Columns,
        rates: [f64::NAN, 0.0, 0.0],
    });
    assert!(pinhole
        .check_rolling_shutter()
        .unwrap_err()
        .contains("not finite"));
}

/// A panorama's scales and centre are its image size's, so it cannot be given
/// others: not as parameters, by a shift, by a scale or by an image's
/// adjustment.
#[test]
fn a_panorama_is_the_full_sphere_of_its_image_size() {
    let cam = CameraIntrinsics {
        model: CameraModel::Equirectangular,
        width: 2000,
        height: 900,
        rolling_shutter: None,
    };
    let scales = (2000.0 / (2.0 * PI), 900.0 / PI);
    assert_eq!(cam.focal_lengths(), scales);
    assert_eq!(cam.principal_point(), (1000.0, 450.0));
    assert_eq!(cam.with_principal_point(3.0, 4.0), cam);
    assert_eq!(cam.with_focal(3.0), cam);

    let half = cam.scaled(0.5, 1000, 450);
    assert_eq!((half.width, half.height), (1000, 450));
    assert_eq!(half.principal_point(), (500.0, 225.0));
    assert_eq!(half.focal_lengths(), (scales.0 * 0.5, scales.1 * 0.5));

    let mut old = SfmrCamera::from(&cam);
    assert!(old.parameters.is_empty());
    assert_eq!(CameraIntrinsics::try_from(&old).unwrap(), cam);
    old.parameters.insert("focal_length_x".into(), scales.0);
    let err = refusal(&old);
    let parameter = "focal_length_x".to_string();
    let expected = CameraParameterError::PanoramaParameter { parameter };
    assert_eq!(err.to_string(), expected.to_string());
    let message = err.to_string();
    assert!(message.contains("empty parameter map"), "{message}");
    assert!(message.contains("part of the sphere"), "{message}");

    for (width, height) in [(0, 900), (2000, 0)] {
        let empty = SfmrCamera {
            width,
            height,
            ..SfmrCamera::from(&cam)
        };
        let err = refusal(&empty);
        let expected = CameraParameterError::PanoramaSize { width, height };
        assert_eq!(err.to_string(), expected.to_string());
    }

    let none = IntrinsicAdjustment::default();
    assert_eq!(cam.check_adjustment(&none, None), Ok(()));
    let focal = IntrinsicAdjustment {
        focal: 0.01,
        ..none
    };
    let shift = IntrinsicAdjustment {
        principal_point: [0.0, 0.01],
        ..none
    };
    for adjustment in [focal, shift] {
        let message = cam.check_adjustment(&adjustment, None).unwrap_err();
        assert!(
            message.contains("no focal length or principal point"),
            "{message}"
        );
    }
}
