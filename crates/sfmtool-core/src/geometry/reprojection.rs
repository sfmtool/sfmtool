// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Batched reprojection residuals for images sharing one camera model.
//!
//! Composes per-image world-to-camera poses with the model-general
//! [`CameraIntrinsics::ray_to_pixel`] projection (canonical camera frame: the
//! camera looks along `−Z`). Whether the camera sees a point is judged by the
//! rule of `geometry::pose_residual`, the one growth and pose refinement use.
//! A measurement function, not an optimizer. Specified in
//! `specs/core/geometry/reprojection-residuals.md`.

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use rayon::prelude::*;

use crate::geometry::pose_residual::{in_front, observed_ray};
use crate::CameraIntrinsics;

/// Why [`reprojection_residuals`] refused its arrays: one whose length does
/// not fit the others, or an observation's index past the images or points.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReprojectionInputError {
    /// `quats_wxyz` is not four values per image.
    QuaternionsLength {
        /// `quats_wxyz.len()`.
        len: usize,
    },
    /// `translations` is not three values per image.
    TranslationsLength {
        /// `translations.len()`.
        len: usize,
        /// The image count, `quats_wxyz.len() / 4`.
        images: usize,
    },
    /// `points` is not three values per point.
    PointsLength {
        /// `points.len()`.
        len: usize,
    },
    /// `obs_pt` is not one entry per observation.
    ObsPointLength {
        /// `obs_pt.len()`.
        len: usize,
        /// The observation count, `obs_img.len()`.
        observations: usize,
    },
    /// `uv` is not two values per observation.
    UvLength {
        /// `uv.len()`.
        len: usize,
        /// The observation count, `obs_img.len()`.
        observations: usize,
    },
    /// An `obs_img` entry is past the images.
    ImageIndex {
        /// The observation.
        observation: usize,
        /// Its image index.
        index: u32,
        /// The image count.
        images: usize,
    },
    /// An `obs_pt` entry is past the points.
    PointIndex {
        /// The observation.
        observation: usize,
        /// Its point index.
        index: u32,
        /// The point count.
        points: usize,
    },
}

impl std::fmt::Display for ReprojectionInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QuaternionsLength { len } => write!(
                f,
                "quaternions_wxyz must hold four values per image, got {len} values"
            ),
            Self::TranslationsLength { len, images } => write!(
                f,
                "translations must hold three values per image, got {len} values for {images} images"
            ),
            Self::PointsLength { len } => write!(
                f,
                "points must hold three values per point, got {len} values"
            ),
            Self::ObsPointLength { len, observations } => write!(
                f,
                "obs_point must have one entry per observation, got {len} for {observations} \
                 observations"
            ),
            Self::UvLength { len, observations } => write!(
                f,
                "uv must hold two values per observation, got {len} values for {observations} \
                 observations"
            ),
            Self::ImageIndex {
                observation,
                index,
                images,
            } => write!(
                f,
                "obs_image[{observation}] = {index} is out of range for {images} images"
            ),
            Self::PointIndex {
                observation,
                index,
                points,
            } => write!(
                f,
                "obs_point[{observation}] = {index} is out of range for {points} points"
            ),
        }
    }
}

impl std::error::Error for ReprojectionInputError {}

/// Per-observation reprojection residual `(proj − observed)` in pixels for a
/// set of images sharing one camera model.
///
/// - `quats_wxyz`: `n_img * 4`, world-to-camera rotation per image (WXYZ).
/// - `translations`: `n_img * 3`, world-to-camera translation per image.
/// - `points`: `n_pt * 3`, world points (canonical frame). A non-finite point
///   is treated as invalid.
/// - `uv`: `n_obs * 2`, observed pixels.
/// - `obs_img` / `obs_pt`: per-observation image and point indices.
/// - `invalid_residual`: magnitude assigned (on the x component, y = 0) when
///   the camera does not see the point or it is outside the model's valid
///   domain ([`CameraIntrinsics::ray_to_pixel`] returns `None`). The camera
///   does not see a point behind a perspective camera (`z >= 0`), a point
///   with no positive range along the observation's ray for a ray-path
///   camera (fisheye, equirectangular), or any point observed at a pixel the
///   lens maps no ray to, the rule of `geometry::pose_residual`. The
///   observation is kept as a large-residual outlier rather than dropped, so
///   trims/inlier counts see it. Pass `f64::INFINITY` to exclude by norm, or
///   a large finite value (e.g. `1e6`) to keep it finite for a least-squares
///   residual.
///
/// Returns a flat `Vec` of length `n_obs * 2` (`dx, dy` per observation).
///
/// # Errors
///
/// A [`ReprojectionInputError`] when `quats_wxyz` is not four values per
/// image, `translations` not three per image, `points` not three per point,
/// `obs_pt` or `uv` not one entry or two values per entry of `obs_img`, or an
/// index in `obs_img` / `obs_pt` past the images or the points. Nothing is
/// computed before the checks pass.
#[allow(clippy::too_many_arguments)]
pub fn reprojection_residuals(
    cam: &CameraIntrinsics,
    quats_wxyz: &[f64],
    translations: &[f64],
    points: &[f64],
    uv: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    invalid_residual: f64,
) -> Result<Vec<f64>, ReprojectionInputError> {
    check_inputs(quats_wxyz, translations, points, uv, obs_img, obs_pt)?;
    let n_obs = obs_img.len();
    let n_img = quats_wxyz.len() / 4;
    let quats: Vec<UnitQuaternion<f64>> = (0..n_img)
        .map(|i| {
            let o = i * 4;
            UnitQuaternion::from_quaternion(Quaternion::new(
                quats_wxyz[o],
                quats_wxyz[o + 1],
                quats_wxyz[o + 2],
                quats_wxyz[o + 3],
            ))
        })
        .collect();

    let mut out = vec![0.0f64; n_obs * 2];
    out.par_chunks_mut(2).enumerate().for_each(|(k, r)| {
        let im = obs_img[k] as usize;
        let pt = obs_pt[k] as usize;
        let x = points[pt * 3];
        let y = points[pt * 3 + 1];
        let z = points[pt * 3 + 2];
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            r[0] = invalid_residual;
            r[1] = 0.0;
            return;
        }
        let t = im * 3;
        let cam_pt = quats[im] * Vector3::new(x, y, z)
            + Vector3::new(translations[t], translations[t + 1], translations[t + 2]);
        let obs = [uv[k * 2], uv[k * 2 + 1]];
        let seen = in_front(cam, observed_ray(cam, &obs).as_ref(), &cam_pt);
        match seen
            .then(|| cam.ray_to_pixel([cam_pt.x, cam_pt.y, cam_pt.z]))
            .flatten()
        {
            Some((u, v)) => {
                r[0] = u - obs[0];
                r[1] = v - obs[1];
            }
            None => {
                r[0] = invalid_residual;
                r[1] = 0.0;
            }
        }
    });
    Ok(out)
}

/// Check the arrays of [`reprojection_residuals`] against each other.
fn check_inputs(
    quats_wxyz: &[f64],
    translations: &[f64],
    points: &[f64],
    uv: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
) -> Result<(), ReprojectionInputError> {
    if !quats_wxyz.len().is_multiple_of(4) {
        return Err(ReprojectionInputError::QuaternionsLength {
            len: quats_wxyz.len(),
        });
    }
    let images = quats_wxyz.len() / 4;
    if translations.len() != images * 3 {
        return Err(ReprojectionInputError::TranslationsLength {
            len: translations.len(),
            images,
        });
    }
    if !points.len().is_multiple_of(3) {
        return Err(ReprojectionInputError::PointsLength { len: points.len() });
    }
    let observations = obs_img.len();
    if obs_pt.len() != observations {
        return Err(ReprojectionInputError::ObsPointLength {
            len: obs_pt.len(),
            observations,
        });
    }
    if uv.len() != observations * 2 {
        return Err(ReprojectionInputError::UvLength {
            len: uv.len(),
            observations,
        });
    }
    if let Some(k) = obs_img.iter().position(|&i| i as usize >= images) {
        return Err(ReprojectionInputError::ImageIndex {
            observation: k,
            index: obs_img[k],
            images,
        });
    }
    let n_pt = points.len() / 3;
    if let Some(k) = obs_pt.iter().position(|&p| p as usize >= n_pt) {
        return Err(ReprojectionInputError::PointIndex {
            observation: k,
            index: obs_pt[k],
            points: n_pt,
        });
    }
    Ok(())
}

/// Fraction of observations whose reprojection residual norm is below
/// `threshold_px`. `residuals` is the flat `(dx, dy)` output of
/// [`reprojection_residuals`].
pub fn inlier_fraction(residuals: &[f64], threshold_px: f64) -> f64 {
    let n = residuals.len() / 2;
    if n == 0 {
        return 0.0;
    }
    let count = (0..n)
        .filter(|&k| residuals[2 * k].hypot(residuals[2 * k + 1]) < threshold_px)
        .count();
    count as f64 / n as f64
}

#[cfg(test)]
mod tests;
