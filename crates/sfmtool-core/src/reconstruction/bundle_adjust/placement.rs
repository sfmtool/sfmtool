// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Where the adjustment stands a point its answer does not fit: one the passes
//! left set aside, or one with no finite coordinate or no valid residual at
//! the state the solves ended at. The adjustment keeps such a point with its
//! whole track, so it needs a finite place in the frame of the adjusted
//! cameras. `specs/core/reconstruction/bundle-adjust.md` § "5. The points that
//! do not fit" is the design.

use nalgebra::Vector3;

use super::{Problem, SolveState};
use crate::camera::intrinsics::ImageIntrinsicsList;
use crate::camera::RollingShutterScanlines;
use crate::geometry::bundle_adjust::{
    retriangulate_points_at, CameraRelease, ImageClass, Inclusion, INVALID_RESIDUAL,
};
use crate::progress::Progress;

/// The shortest mean of unit directions that still states a direction.
const SHORTEST_MEAN_DIRECTION: f64 = 1e-6;

impl Problem<'_> {
    /// Place each point `targets` marks at the poses and cameras of `state`,
    /// writing its row and representation there and nothing else.
    ///
    /// A point starts at its coordinate in `start`, the state the adjustment
    /// was handed, moved with the cameras that observe it ([`carried`]): those
    /// `inclusion` classes fitting, or all of them where none is. Where two or
    /// more of its observations are in fitting images it is then
    /// re-triangulated from them, the set-aside ones included, and takes the
    /// new place unless its squared residual over them is higher there. Where
    /// neither gives a finite row, which needs a coordinate in `start` that is
    /// not finite, the point becomes the direction of its first observation's
    /// ray. So every row written is finite.
    ///
    /// Every marked point has an observation in the solve.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn place_points(
        &self,
        start: &SolveState,
        state: &mut SolveState,
        releases: &[CameraRelease],
        scanlines: &[Option<RollingShutterScanlines>],
        inclusion: &Inclusion,
        targets: &[bool],
        progress: &Progress<'_>,
    ) {
        let marked: Vec<usize> = (0..targets.len()).filter(|&p| targets[p]).collect();
        // Each marked point's observations, and those of them in images whose
        // pose is one to place a point by.
        let mut observations = vec![Vec::new(); targets.len()];
        let mut fitting = vec![Vec::new(); targets.len()];
        for (o, (&p, &i)) in self.obs_pt.iter().zip(self.obs_img).enumerate() {
            if targets[p as usize] {
                observations[p as usize].push(o);
                if inclusion.images[i as usize] == ImageClass::Fitting {
                    fitting[p as usize].push(o);
                }
            }
        }

        for &p in &marked {
            let of = if fitting[p].is_empty() {
                &observations[p]
            } else {
                &fitting[p]
            };
            let images: Vec<usize> = of.iter().map(|&o| self.obs_img[o] as usize).collect();
            state.is_dir[p] = start.is_dir[p];
            state.points[p] = carried(start.points[p], start.is_dir[p], &images, start, state);
        }

        let mut placed = state.clone();
        retriangulate_points_at(
            &self.cameras(state, releases, scanlines),
            &state.quats,
            &state.trans,
            &mut placed.points,
            &mut placed.is_dir,
            self.uv,
            self.obs_img,
            self.obs_pt,
            self.constraints,
            inclusion,
            targets,
            self.options.free_points.cross,
            self.options.passes.tracks.min_track,
            progress,
        )
        // The arrays the solves ran over, at the state they returned.
        .expect("the gathered input of the re-triangulation is consistent");
        let at_carried = self.measure(state, releases, scanlines);
        let at_placed = self.measure(&placed, releases, scanlines);
        let cost = |norms: &[f64], p: usize| -> f64 {
            fitting[p]
                .iter()
                .map(|&o| norms[o].min(INVALID_RESIDUAL).powi(2))
                .sum()
        };
        for &p in &marked {
            if is_finite(&placed.points[p])
                && (!is_finite(&state.points[p]) || cost(&at_placed, p) <= cost(&at_carried, p))
            {
                state.points[p] = placed.points[p];
                state.is_dir[p] = placed.is_dir[p];
            }
        }

        if marked.iter().all(|&p| is_finite(&state.points[p])) {
            return;
        }
        let cameras = self.cameras(state, releases, scanlines);
        let intrinsics = ImageIntrinsicsList::new(
            cameras.cameras,
            self.image_camera,
            cameras.image_adjustments.as_deref().unwrap_or_default(),
            cameras.rolling_shutter_scanlines.unwrap_or_default(),
        );
        let mut rows = Vec::new();
        for &p in marked.iter().filter(|&&p| !is_finite(&state.points[p])) {
            let o = observations[p][0];
            let i = self.obs_img[o] as usize;
            // A pixel the lens gives no ray for takes the viewing direction.
            let ray = intrinsics
                .of(i)
                .pixel_to_ray(self.uv[o][0], self.uv[o][1])
                .filter(is_finite)
                .unwrap_or([0.0, 0.0, -1.0]);
            let to_world = state.quats[i].inverse();
            let direction = (to_world * Vector3::from(ray)).normalize();
            // A point ranged at a finite distance is a position, which the
            // caller of this snaps onto that distance.
            let ranged = self.constraints.is_some_and(|c| c.distance[p].is_finite());
            let row = if ranged {
                direction - to_world * state.trans[i]
            } else {
                direction
            };
            rows.push((p, row.into(), !ranged));
        }
        for (p, row, dir) in rows {
            state.points[p] = row;
            state.is_dir[p] = dir;
        }
    }
}

fn is_finite(row: &[f64; 3]) -> bool {
    row.iter().all(|c| c.is_finite())
}

/// `row` moved from the poses of `from` to those of `to` with the cameras
/// `images`: each camera carries the point at the place it had in that
/// camera's own frame, and the answer is the mean over the cameras, a unit
/// vector for a direction (`is_dir`). A point one camera observes keeps its
/// place in that camera's frame exactly.
fn carried(
    row: [f64; 3],
    is_dir: bool,
    images: &[usize],
    from: &SolveState,
    to: &SolveState,
) -> [f64; 3] {
    let x = Vector3::from(row);
    let moved: Vec<Vector3<f64>> = images
        .iter()
        .map(|&i| {
            let back = to.quats[i].inverse();
            if is_dir {
                (back * (from.quats[i] * x)).normalize()
            } else {
                back * (from.quats[i] * x + from.trans[i] - to.trans[i])
            }
        })
        .collect();
    let mean = moved.iter().sum::<Vector3<f64>>() / moved.len() as f64;
    if !is_dir {
        return mean.into();
    }
    let length = mean.norm();
    if length < SHORTEST_MEAN_DIRECTION {
        return moved[0].into();
    }
    (mean / length).into()
}
