// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Binding for the resection of one image's pose from 2D-3D correspondences
//! ([`sfmtool_core::geometry::resect_pose()`]).

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use numpy::{PyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::geometry::{resect_pose as core_resect_pose, ResectPoseOptions};

use crate::geometry::reconstruction_growth::read_rows;
use crate::geometry::PyCameraIntrinsics;
use crate::helpers::value_err;

/// Estimate one image's world-to-camera pose from 2D-3D correspondences,
/// refine it, and score it against every correspondence (see
/// ``specs/core/geometry/absolute-pose.md`` § "Resect a pose").
///
/// Runs ``estimate_absolute_pose`` on the pixels at a 4 px threshold. When
/// its consensus has at least ``min_consensus`` correspondences, runs
/// ``refine_absolute_pose`` from that pose (5 trim rounds keeping 0.6, 3 px)
/// on the consensus correspondences, or on all of them when
/// ``refine_on_consensus`` is false. Otherwise runs the same refinement on
/// all the correspondences from each initial pose in turn, stopping after
/// the first whose inlier fraction is above 0.4, and keeps the best.
///
/// Args:
///     camera: ``CameraIntrinsics`` for the observations.
///     uv: (N, 2) float64 observed pixels.
///     points: (N, 3) float64 world points (canonical frame).
///     init_quaternions_wxyz: Optional (M, 4) float64 world-to-camera
///         rotations (WXYZ) to refine from when RANSAC gives no usable
///         consensus, in the order to try them. Given together with
///         ``init_translations``.
///     init_translations: Optional (M, 3) float64 translations of those
///         poses.
///     min_consensus: A RANSAC consensus smaller than this is not used
///         (default 12). The estimator's own floor of 6 still applies.
///     seed: RANSAC sampler seed; same inputs + seed => identical output
///         (default 0).
///     refine_on_consensus: Refine the RANSAC pose on the consensus
///         correspondences alone (default True) or on all of them.
///
/// Returns:
///     A dict ``{"quaternion_wxyz" (4,), "translation" (3,),
///     "inlier_fraction", "consensus"}`` for the canonical world-to-camera
///     pose, or ``None`` when there is no pose (fewer than three
///     correspondences or no consensus of ``min_consensus``, and no initial
///     pose). ``inlier_fraction`` is the share of all N correspondences
///     within 3 px. ``consensus`` is the (N,) bool mask of the RANSAC
///     consensus, or ``None`` when the pose came from an initial pose.
///
/// Raises:
///     ValueError: When an array has the wrong shape, ``uv`` and ``points``
///         differ in length, only one of the two initial-pose arrays is
///         given or they differ in length, or a pixel, a point or an initial
///         pose is not finite.
#[pyfunction]
#[pyo3(signature = (
    camera,
    uv,
    points,
    *,
    init_quaternions_wxyz=None,
    init_translations=None,
    min_consensus=12,
    seed=0,
    refine_on_consensus=true,
))]
#[allow(clippy::too_many_arguments)]
pub fn resect_pose<'py>(
    py: Python<'py>,
    camera: PyRef<'_, PyCameraIntrinsics>,
    uv: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    init_quaternions_wxyz: Option<PyReadonlyArray2<'py, f64>>,
    init_translations: Option<PyReadonlyArray2<'py, f64>>,
    min_consensus: usize,
    seed: u64,
    refine_on_consensus: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let uv_rows = read_rows::<2>(&uv, "uv")?;
    let world = read_rows::<3>(&points, "points")?;
    let init_poses: Vec<(UnitQuaternion<f64>, Vector3<f64>)> =
        match (&init_quaternions_wxyz, &init_translations) {
            (None, None) => Vec::new(),
            (Some(q), Some(t)) => {
                let q = read_rows::<4>(q, "init_quaternions_wxyz")?;
                let t = read_rows::<3>(t, "init_translations")?;
                if q.len() != t.len() {
                    return Err(value_err(format!(
                        "init_quaternions_wxyz has {} rows but init_translations has {}",
                        q.len(),
                        t.len()
                    )));
                }
                q.iter()
                    .zip(&t)
                    .map(|(q, t)| {
                        (
                            UnitQuaternion::from_quaternion(Quaternion::new(
                                q[0], q[1], q[2], q[3],
                            )),
                            Vector3::from(*t),
                        )
                    })
                    .collect()
            }
            _ => {
                return Err(value_err(
                    "init_quaternions_wxyz and init_translations must be given together"
                        .to_string(),
                ));
            }
        };
    let options = ResectPoseOptions {
        min_consensus,
        seed,
        refine_on_consensus,
    };
    let Some(out) = core_resect_pose(&camera.inner, &uv_rows, &world, &init_poses, &options)
        .map_err(value_err)?
    else {
        return Ok(None);
    };
    let d = PyDict::new(py);
    let q = out.rotation.into_inner();
    d.set_item(
        "quaternion_wxyz",
        PyArray1::from_vec(py, vec![q.w, q.i, q.j, q.k]),
    )?;
    d.set_item(
        "translation",
        PyArray1::from_vec(
            py,
            vec![out.translation.x, out.translation.y, out.translation.z],
        ),
    )?;
    d.set_item("inlier_fraction", out.inlier_fraction)?;
    match out.consensus {
        Some(rows) => {
            let mut mask = vec![false; uv_rows.len()];
            for k in rows {
                mask[k] = true;
            }
            d.set_item("consensus", PyArray1::from_vec(py, mask))?;
        }
        None => d.set_item("consensus", py.None())?,
    }
    Ok(Some(d))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(resect_pose, m)?)?;
    Ok(())
}
