// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Batch triangulation with observability diagnostics.
//!
//! The least-squares closest point to a track's observation rays (the midpoint
//! estimate) is the solution of `A p = b` with
//! `A = Σ(I − dᵢdᵢᵀ)` and `b = Σ(I − dᵢdᵢᵀ)cᵢ`, where `dᵢ` is the unit
//! world-space ray of observation `i` and `cᵢ` its camera center. The solve
//! already reveals how well the depth is observed: the spectrum of `A` is `0`
//! along a direction with no parallax and grows with the spread of the rays.
//! [`triangulate_batch`] returns that spectrum (and the condition number) for
//! free alongside the point, and [`depth_uncertainty_batch`] layers the
//! noise-calibrated depth uncertainty on top when a caller supplies a per-ray
//! angular noise model.
//!
//! Tracks are flattened CSR-style, the same shape as the reconstruction's
//! `observation_offsets`: track `t` owns `dirs[offsets[t]..offsets[t+1]]` and
//! the matching `centers`. The functions are pure and IO-free — building the
//! rays (un-projection, distortion, pose) is the caller's concern.
//!
//! See `specs/core/reconstruction/batch-triangulation-api.md` for the design.
//!
//! [`point_or_bearing`] sits beside the two batch functions and takes the same
//! ray layout: it fits a bearing and a point to each track and says whether
//! the rays ask for a depth, by a likelihood-ratio test against a per-ray
//! noise level. See `specs/core/reconstruction/batch-triangulation-api.md`
//! § "Point or bearing".
//!
//! Two layers sit on top of this one, each in its own submodule and each
//! re-exported here so a caller's path stays short:
//!
//! - [`points`] carries the per-track **rules** -- the angular floor,
//!   cheirality and its per-observation prune, the reprojection bar, what a
//!   track of one observation becomes, and a caller-held distance -- and says
//!   which of them decided each track, over every observation or, under the
//!   consensus fit, over those most of the track agree on. With every rule off
//!   it is this solve.
//! - [`retriangulate`] is the one operation a caller holding a whole
//!   reconstruction asks for: re-solve these points of it, at its own poses and
//!   its own lenses, and hand back the value that holds the answers.
//!
//! The "re" is only in the second. This module and [`points`] triangulate from
//! whatever rays they are given, with no opinion about whether those tracks
//! have ever been triangulated before; [`retriangulate`] is by definition
//! solving points a value already holds.
//!
//! See `specs/core/reconstruction/triangulation-rules.md` for both.

pub mod point_or_bearing;
pub mod points;
pub mod retriangulate;

pub use point_or_bearing::{
    bearing_score, bearing_score_batch, fit_point_and_bearing, fit_point_and_bearing_batch,
    is_finite, isotropic_ray_weight, isotropic_ray_weights, observed_ray, BearingScore,
    ObservedRay, PointBearingFit, PointBearingFitOptions, PointBearingInputError,
    DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD, DEFAULT_POINT_FIT_MAX_ITERATIONS,
    DEFAULT_SOFT_L1_SCALE,
};
pub use points::{
    triangulate_points_from_observations, triangulate_points_from_rays, ConsensusOptions,
    ConsensusOptionsError, FewObservations, LikelihoodRule, ObservationSet, PointCensus,
    PointDistance, PointFit, PointRules, PointVerdict, RaySet, TriangulatedPoints,
    CONSENSUS_EXHAUSTIVE_OBSERVATIONS, CONSENSUS_SAMPLED_PAIRS, FALLBACK_DIRECTION,
};
pub use retriangulate::{
    retriangulate_points, DisagreeingObservation, GeometryChange, RetriangulateError,
    RetriangulateOptions, RetriangulateOutcome, RetriangulateReport, RetriangulateWhich,
    RetriangulatedPoint,
};

use nalgebra::{Matrix3, Point3, SymmetricEigen, Vector3};

/// One track's triangulation and the observability diagnostics the linear solve
/// computes alongside the point. Geometric fields are always populated.
#[derive(Debug, Clone, Copy)]
pub struct Triangulation {
    /// Least-squares closest point to the rays (the midpoint estimate). When
    /// the rays are exactly parallel (depth unobservable) this is the
    /// minimum-norm solution in the observable subspace; `condition_number`
    /// and `eigenvalues` flag that case.
    pub point: Point3<f64>,
    /// Eigenvalues of `A = Σ(I − dᵢdᵢᵀ)`, ascending. `eigenvalues[0] → 0` marks
    /// parallel rays (depth unobservable). `Σ eigenvalues = 2·K`.
    pub eigenvalues: [f64; 3],
    /// Condition number `λ_max / λ_min` of `A` (`∞` when exactly degenerate). A
    /// cheap geometric indicator — but note it scales with track length `K`, so
    /// it is a proxy, not the decision variable (see [`depth_uncertainty_batch`]).
    pub condition_number: f64,
    /// `point` has positive depth in every observing camera (lies in front of
    /// each, not behind). False means the least-squares point landed behind a
    /// camera, so the finite position is non-physical. Also false for an empty
    /// track.
    pub in_front_of_all_cameras: bool,
}

/// Depth uncertainty along the mean viewing direction, from the inverse-
/// variance-weighted normal matrix.
#[derive(Debug, Clone, Copy)]
pub struct DepthUncertainty {
    /// Depth of the point along the mean viewing direction, measured from the
    /// camera-cloud centroid.
    pub depth: f64,
    /// 1σ depth uncertainty along the mean viewing direction (`∞` when the
    /// depth is unobservable).
    pub sigma: f64,
    /// Inverse-depth z-score `depth / sigma`. Small (≲ 3-4) ⇒ statistically
    /// indistinguishable from infinity. Scale-free; a diagnostic (the Wald form
    /// of the point-or-bearing test, which is what decides), reliable only on
    /// a non-degenerate solve (it divides by the solved depth, which is noise
    /// when the rays are near-parallel).
    pub inverse_depth_z: f64,
    /// Farthest depth this track's geometry can tell from infinity:
    /// `B⊥ / σ_ray`, the perpendicular camera baseline over the RMS per-ray
    /// angular noise — equivalently the depth at which `inverse_depth_z` would
    /// fall to 1. Computed from the camera geometry and noise alone, *not* the
    /// solved point, so it stays meaningful where `inverse_depth_z` goes
    /// unstable. Read against the camera extents (`finite_horizon`), it says
    /// whether the capture can resolve a point at its own scale.
    pub resolvable_distance: f64,
}

/// Relative tolerance for treating an eigenvalue as zero (degenerate direction).
const EIGENVALUE_REL_TOL: f64 = 1e-12;

/// What [`triangulate_batch`], [`triangulate_track`] and
/// [`depth_uncertainty_batch`] refuse: rays, offsets and per-ray or per-track
/// arrays that do not fit together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TriangulationInputError {
    /// `dirs` and `centers` differ in length.
    CentersLength {
        /// `dirs.len()`.
        dirs: usize,
        /// `centers.len()`.
        centers: usize,
    },
    /// `offsets` decreases.
    OffsetsDecreasing {
        /// The position of the first offset below its predecessor.
        index: usize,
        /// That offset.
        value: usize,
        /// The offset before it.
        previous: usize,
    },
    /// The last offset is past the rays.
    OffsetsPastRays {
        /// The last offset.
        last: usize,
        /// The number of rays.
        rays: usize,
    },
    /// `sigma_rad` does not hold one entry per ray.
    SigmaLength {
        /// `sigma_rad.len()`.
        sigma_rad: usize,
        /// The number of rays.
        rays: usize,
    },
    /// `tris` does not hold one entry per track.
    TriangulationsLength {
        /// `tris.len()`.
        tris: usize,
        /// The number of tracks `offsets` delimits.
        tracks: usize,
    },
}

impl std::fmt::Display for TriangulationInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CentersLength { dirs, centers } => write!(
                f,
                "dirs and centers must have the same length, got {dirs} and {centers}"
            ),
            Self::OffsetsDecreasing {
                index,
                value,
                previous,
            } => write!(
                f,
                "offsets must be non-decreasing, got {value} after {previous} at index {index}"
            ),
            Self::OffsetsPastRays { last, rays } => {
                write!(f, "offsets[-1] = {last} exceeds the number of rays {rays}")
            }
            Self::SigmaLength { sigma_rad, rays } => write!(
                f,
                "sigma_rad must have one entry per ray, got {sigma_rad} for {rays} rays"
            ),
            Self::TriangulationsLength { tris, tracks } => write!(
                f,
                "tris must have one entry per track, got {tris} for {tracks} tracks"
            ),
        }
    }
}

impl std::error::Error for TriangulationInputError {}

/// The first fault of CSR `offsets` over `rays` rays: an offset below its
/// predecessor, or a last offset past the rays. Shared by this module's batch
/// functions and [`point_or_bearing`]'s, which name the fault in their own
/// error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OffsetsFault {
    /// `offsets[index] = value` is below `offsets[index - 1] = previous`.
    Decreasing {
        index: usize,
        value: usize,
        previous: usize,
    },
    /// The last offset is past the rays.
    PastRays { last: usize },
}

/// Check CSR `offsets` over `rays` rays: non-decreasing and ending at or before
/// the last ray, so every track's range indexes the rays. Empty `offsets` is
/// no tracks.
pub(crate) fn check_offsets(offsets: &[usize], rays: usize) -> Result<(), OffsetsFault> {
    if let Some(k) = offsets.windows(2).position(|w| w[1] < w[0]) {
        return Err(OffsetsFault::Decreasing {
            index: k + 1,
            value: offsets[k + 1],
            previous: offsets[k],
        });
    }
    match offsets.last() {
        Some(&last) if last > rays => Err(OffsetsFault::PastRays { last }),
        _ => Ok(()),
    }
}

/// Check `dirs` against `centers` and `offsets`, as every function here does.
fn check_rays(
    dirs: &[Vector3<f64>],
    centers: &[Point3<f64>],
    offsets: &[usize],
) -> Result<(), TriangulationInputError> {
    if dirs.len() != centers.len() {
        return Err(TriangulationInputError::CentersLength {
            dirs: dirs.len(),
            centers: centers.len(),
        });
    }
    check_offsets(offsets, dirs.len()).map_err(|fault| match fault {
        OffsetsFault::Decreasing {
            index,
            value,
            previous,
        } => TriangulationInputError::OffsetsDecreasing {
            index,
            value,
            previous,
        },
        OffsetsFault::PastRays { last } => TriangulationInputError::OffsetsPastRays {
            last,
            rays: dirs.len(),
        },
    })
}

/// Triangulate a batch of tracks. `dirs` are unit world-space rays; `centers`
/// the matching camera centers (`dirs.len() == centers.len()`); `offsets`
/// (len `M+1`) delimits the `M` tracks CSR-style.
///
/// The cost is `O(K)` to assemble `A` per track plus one fixed 3×3 symmetric
/// eigensolve, so the whole-reconstruction cost is just that summed over tracks.
///
/// # Errors
///
/// [`TriangulationInputError::CentersLength`] when `dirs` and `centers`
/// differ in length, and [`TriangulationInputError::OffsetsDecreasing`] or
/// [`TriangulationInputError::OffsetsPastRays`] when `offsets` decreases or
/// ends past the rays. Offsets need not start at 0 nor end at the last ray: the
/// rays outside every track are not read.
pub fn triangulate_batch(
    dirs: &[Vector3<f64>],
    centers: &[Point3<f64>],
    offsets: &[usize],
) -> Result<Vec<Triangulation>, TriangulationInputError> {
    check_rays(dirs, centers, offsets)?;
    let m = offsets.len().saturating_sub(1);
    let identity = Matrix3::<f64>::identity();
    let mut out = Vec::with_capacity(m);

    for t in 0..m {
        let start = offsets[t];
        let end = offsets[t + 1];

        // Normal matrix A = Σ(I − dᵢdᵢᵀ) and rhs b = Σ(I − dᵢdᵢᵀ)cᵢ.
        let mut a = Matrix3::<f64>::zeros();
        let mut b = Vector3::<f64>::zeros();
        for i in start..end {
            let d = dirs[i];
            let proj = identity - d * d.transpose();
            a += proj;
            b += proj * centers[i].coords;
        }

        let eig = SymmetricEigen::new(a);

        // Sort the eigenpairs ascending. A is PSD, so clamp tiny negative
        // round-off to zero for the reported spectrum.
        let mut order = [0usize, 1, 2];
        order.sort_by(|&i, &j| {
            eig.eigenvalues[i]
                .partial_cmp(&eig.eigenvalues[j])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let eigenvalues = [
            eig.eigenvalues[order[0]].max(0.0),
            eig.eigenvalues[order[1]].max(0.0),
            eig.eigenvalues[order[2]].max(0.0),
        ];

        // Minimum-norm least-squares point via the eigendecomposition: invert
        // only the observable directions (λ above the relative tolerance).
        let lambda_max = eigenvalues[2];
        let tol = lambda_max * EIGENVALUE_REL_TOL;
        let mut p = Vector3::<f64>::zeros();
        for &k in &order {
            let lambda = eig.eigenvalues[k];
            if lambda > tol {
                let v = eig.eigenvectors.column(k).into_owned();
                p += (v.dot(&b) / lambda) * v;
            }
        }
        let point = Point3::from(p);

        let condition_number = if eigenvalues[0] > 0.0 {
            eigenvalues[2] / eigenvalues[0]
        } else {
            f64::INFINITY
        };

        // The point must lie in front of every observing camera: the ray from
        // the camera to the point agrees with the un-projected direction.
        let mut in_front_of_all_cameras = end > start;
        for i in start..end {
            if (point.coords - centers[i].coords).dot(&dirs[i]) <= 0.0 {
                in_front_of_all_cameras = false;
                break;
            }
        }

        out.push(Triangulation {
            point,
            eigenvalues,
            condition_number,
            in_front_of_all_cameras,
        });
    }

    Ok(out)
}

/// Triangulate one track, or `None` when the rays state no usable point.
///
/// [`triangulate_batch`] over a single track, plus the three signals that make
/// a solve unusable rather than merely imprecise: a non-finite position, an
/// infinite condition number (the depth is not observable at all), or a point
/// behind one of the cameras that see it. The edits that re-solve one track --
/// a shortened one, or one whose camera moved -- share this so they cannot
/// disagree about which solves they will accept.
///
/// # Errors
///
/// [`TriangulationInputError::CentersLength`] when `dirs` and `centers`
/// differ in length.
pub fn triangulate_track(
    dirs: &[Vector3<f64>],
    centers: &[Point3<f64>],
) -> Result<Option<Triangulation>, TriangulationInputError> {
    let offsets = [0usize, dirs.len()];
    let tri = triangulate_batch(dirs, centers, &offsets)?[0];
    Ok((tri.point.coords.iter().all(|c| c.is_finite())
        && tri.condition_number.is_finite()
        && tri.in_front_of_all_cameras)
        .then_some(tri))
}

/// Depth uncertainty along the mean viewing direction for each track.
///
/// `sigma_rad` is the per-ray angular noise (e.g. `noise_px / fᵢ`), indexed the
/// same as `dirs`/`centers`. The weighted normal matrix
/// `M = Σ (1/(ρᵢσᵢ)²)(I − dᵢdᵢᵀ)` (with range `ρᵢ = ‖point − cᵢ‖`) is the
/// Fisher information of the point; its inverse along the mean viewing
/// direction gives the depth variance. `tris` are the corresponding
/// [`triangulate_batch`] results, supplying each point and providing the same
/// CSR layout via `offsets`.
///
/// # Errors
///
/// What [`triangulate_batch`] refuses, and
/// [`TriangulationInputError::SigmaLength`] when `sigma_rad` does not hold one
/// entry per ray or [`TriangulationInputError::TriangulationsLength`] when
/// `tris` does not hold one entry per track.
pub fn depth_uncertainty_batch(
    tris: &[Triangulation],
    dirs: &[Vector3<f64>],
    centers: &[Point3<f64>],
    offsets: &[usize],
    sigma_rad: &[f64],
) -> Result<Vec<DepthUncertainty>, TriangulationInputError> {
    check_rays(dirs, centers, offsets)?;
    if sigma_rad.len() != dirs.len() {
        return Err(TriangulationInputError::SigmaLength {
            sigma_rad: sigma_rad.len(),
            rays: dirs.len(),
        });
    }
    let m = offsets.len().saturating_sub(1);
    if tris.len() != m {
        return Err(TriangulationInputError::TriangulationsLength {
            tris: tris.len(),
            tracks: m,
        });
    }
    let identity = Matrix3::<f64>::identity();
    let mut out = Vec::with_capacity(m);

    for t in 0..m {
        let start = offsets[t];
        let end = offsets[t + 1];
        let p = tris[t].point.coords;

        // Mean viewing direction and camera-cloud centroid for this track.
        let mut mean = Vector3::<f64>::zeros();
        let mut centroid = Vector3::<f64>::zeros();
        let mut m_mat = Matrix3::<f64>::zeros();
        for i in start..end {
            let d = dirs[i];
            mean += d;
            centroid += centers[i].coords;
            let rho = (p - centers[i].coords).norm();
            let denom = rho * sigma_rad[i];
            let w = if denom > 0.0 {
                1.0 / (denom * denom)
            } else {
                0.0
            };
            m_mat += w * (identity - d * d.transpose());
        }
        let count = (end - start) as f64;
        let mean_norm = mean.norm();
        let m_dir = if mean_norm > 0.0 {
            mean / mean_norm
        } else if end > start {
            dirs[start]
        } else {
            Vector3::z()
        };
        let centroid = if count > 0.0 {
            centroid / count
        } else {
            Vector3::zeros()
        };
        let depth = (p - centroid).dot(&m_dir);

        // Resolvable distance D_max = B⊥ / σ_ray — the farthest depth this
        // track's geometry can tell from infinity, independent of the (possibly
        // degenerate) solved point. B⊥ is the camera spread perpendicular to the
        // mean viewing direction (2·RMS offset, matching the 2-view baseline);
        // σ_ray is the RMS per-ray angular noise.
        let mut perp_sq_sum = 0.0_f64;
        let mut sigma_sq_sum = 0.0_f64;
        for i in start..end {
            let off = centers[i].coords - centroid;
            let perp = off - off.dot(&m_dir) * m_dir;
            perp_sq_sum += perp.norm_squared();
            sigma_sq_sum += sigma_rad[i] * sigma_rad[i];
        }
        let resolvable_distance = if count > 0.0 {
            let b_perp = 2.0 * (perp_sq_sum / count).sqrt();
            let sigma_ray = (sigma_sq_sum / count).sqrt();
            if sigma_ray > 0.0 {
                b_perp / sigma_ray
            } else {
                f64::INFINITY
            }
        } else {
            0.0
        };

        // Variance along m_dir is mᵀ M⁻¹ m = Σ (m·vⱼ)² / λⱼ. A near-zero λ with
        // non-trivial projection blows the variance up — the depth is
        // unobservable (infinity).
        let eig = SymmetricEigen::new(m_mat);
        let lambda_max = eig.eigenvalues.iter().cloned().fold(0.0_f64, f64::max);
        let tol = lambda_max * EIGENVALUE_REL_TOL;
        let mut variance = 0.0_f64;
        for k in 0..3 {
            let lambda = eig.eigenvalues[k];
            let proj = eig.eigenvectors.column(k).dot(&m_dir);
            let proj_sq = proj * proj;
            if lambda > tol {
                variance += proj_sq / lambda;
            } else if proj_sq > 1e-18 {
                variance = f64::INFINITY;
                break;
            }
        }
        let sigma = variance.sqrt();
        let inverse_depth_z = if sigma > 0.0 && sigma.is_finite() {
            depth / sigma
        } else if sigma == 0.0 {
            // Depth perfectly determined (no noise) — treat as fully finite.
            f64::INFINITY
        } else {
            // sigma is infinite: depth indistinguishable from infinity.
            0.0
        };

        out.push(DepthUncertainty {
            depth,
            sigma,
            inverse_depth_z,
            resolvable_distance,
        });
    }

    Ok(out)
}

#[cfg(test)]
mod tests;
