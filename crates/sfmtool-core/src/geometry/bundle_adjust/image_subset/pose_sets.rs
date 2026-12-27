// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What the image subset adjustment and its consensus compute over sets of
//! poses: the similarity between two states of the same images, and the median
//! of several poses.

use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3, Vector4};

use crate::analysis::alignment::{estimate_alignment_at_rotation, AlignmentParams};
use crate::geometry::rotation::{orthonormalized, rotation_angle};
use crate::geometry::Se3Transform;
use crate::numeric::median_in_place;

/// The rotation between two states, and then the scale and offset, are each
/// fitted in as many rounds, over as large a share of the images after the
/// first, as the camera mode of `align_reconstructions` fits a similarity in.
const ALIGN_PARAMS: AlignmentParams = AlignmentParams {
    rounds: 3,
    keep_fraction: 0.8,
    estimate_scale: true,
};

/// The fewest images a round is fitted over, where there are as many.
const MIN_FITTED: usize = 3;

/// The world-to-camera poses of the images, indexed by image.
#[derive(Clone, Copy)]
pub(in crate::geometry::bundle_adjust) struct Poses<'a> {
    pub(in crate::geometry::bundle_adjust) quats: &'a [UnitQuaternion<f64>],
    pub(in crate::geometry::bundle_adjust) trans: &'a [Vector3<f64>],
}

impl Poses<'_> {
    /// The centre of image `i`'s camera.
    pub(in crate::geometry::bundle_adjust) fn centre(&self, i: usize) -> Vector3<f64> {
        -(self.quats[i].inverse() * self.trans[i])
    }

    /// The rotation taking this state's world axes onto `to`'s, as image `i`
    /// turned.
    pub(super) fn turn(&self, to: &Poses<'_>, i: usize) -> UnitQuaternion<f64> {
        to.quats[i].inverse() * self.quats[i]
    }
}

/// The similarity taking the frame of `from` onto that of `to`, fitted from
/// the poses the two give the images `common`: the rotation is the trimmed
/// chordal mean of the differences between each camera's rotations in the two
/// states, and the scale and offset then map the centres at that rotation. The
/// centres take no part in the rotation, since an error in a centre is not an
/// error in where its camera looks and would turn the whole state. `None`
/// where `common` is empty or no positive scale maps the centres.
pub(in crate::geometry::bundle_adjust) fn similarity_between(
    from: &Poses<'_>,
    to: &Poses<'_>,
    common: &[usize],
) -> Option<Se3Transform> {
    let n = common.len();
    if n == 0 {
        return None;
    }
    let keep = ((ALIGN_PARAMS.keep_fraction * n as f64).round() as usize)
        .max(MIN_FITTED)
        .min(n);
    // Per image, the rotation from one world to the other.
    let between: Vec<Matrix3<f64>> = common
        .iter()
        .map(|&i| from.turn(to, i).to_rotation_matrix().into_inner())
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    let mut kept = n;
    let mut rotation = Matrix3::identity();
    for _ in 0..ALIGN_PARAMS.rounds {
        rotation = orthonormalized(&order[..kept].iter().map(|&k| between[k]).sum());
        let off: Vec<f64> = between
            .iter()
            .map(|r| rotation_angle(&(rotation.transpose() * r)))
            .collect();
        order.sort_unstable_by(|&a, &b| off[a].total_cmp(&off[b]).then(a.cmp(&b)));
        kept = keep;
    }
    let centres = |poses: &Poses<'_>| -> Vec<f64> {
        common
            .iter()
            .flat_map(|&i| <[f64; 3]>::from(poses.centre(i)))
            .collect()
    };
    let fit = estimate_alignment_at_rotation(
        &centres(from),
        &centres(to),
        n,
        &rotation,
        AlignmentParams {
            keep_fraction: keep as f64 / n as f64,
            ..ALIGN_PARAMS
        },
    )
    .ok()?;
    (fit.scale.is_finite() && fit.scale > 0.0).then_some(fit)
}

/// The per-component median of `rotations` as unit quaternions, each first put
/// on the hemisphere of `side` so that `q` and `-q` count as one rotation,
/// normalized, and the per-axis median of `places`. Neither depends on the
/// order of its values. Both are non-empty.
pub(in crate::geometry::bundle_adjust) fn median_pose(
    rotations: impl Iterator<Item = UnitQuaternion<f64>>,
    places: impl Iterator<Item = Vector3<f64>>,
    side: &Vector4<f64>,
) -> (UnitQuaternion<f64>, Vector3<f64>) {
    // nalgebra stores (i, j, k, w).
    let mut parts: [Vec<f64>; 4] = Default::default();
    for q in rotations {
        let c = if q.coords.dot(side) < 0.0 {
            -q.coords
        } else {
            q.coords
        };
        for (part, &c) in parts.iter_mut().zip(c.iter()) {
            part.push(c);
        }
    }
    let [i, j, k, w] = parts.map(|mut v| median_in_place(&mut v));
    let mut axes: [Vec<f64>; 3] = Default::default();
    for p in places {
        for (axis, &x) in axes.iter_mut().zip(p.iter()) {
            axis.push(x);
        }
    }
    let [x, y, z] = axes.map(|mut v| median_in_place(&mut v));
    (
        UnitQuaternion::from_quaternion(Quaternion::new(w, i, j, k)),
        Vector3::new(x, y, z),
    )
}
