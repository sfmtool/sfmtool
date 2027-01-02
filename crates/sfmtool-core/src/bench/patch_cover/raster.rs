// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What of the photographs the patches cover: one coarse raster per
//! photograph, and the cells of it a part of a patch's square lies on.

use nalgebra::{Matrix3, Vector3};

use crate::patch::cloud::OrientedPatch;

use super::starts::Photo;
use super::RESOLUTION;

/// The side of a raster cell, in photograph pixels: a cell counts as covered
/// by its centre alone, so it is small beside the smallest patch, which is 36
/// pixels a side at the default `min_texel_px`.
pub(super) const CELL_PX: u32 = 4;

/// Which cells of the photographs are covered, and by a claim: the squares of
/// the starts chosen for a batch and not yet measured, which are taken off
/// again when the batch is.
pub(super) struct Cover {
    /// Per image, its raster's columns and rows; none for an unposed one.
    sizes: Vec<[usize; 2]>,
    covered: Vec<Vec<bool>>,
    claimed: Vec<Vec<bool>>,
    claims: Vec<(u32, usize)>,
    cells: usize,
    covered_cells: usize,
}

/// The raster cells of one photograph a painting lies on.
pub(super) type Painting = (u32, Vec<usize>);

impl Cover {
    /// Nothing covered, over the posed photographs.
    pub(super) fn new(photos: &[Photo<'_>]) -> Self {
        let sizes: Vec<[usize; 2]> = photos
            .iter()
            .map(|p| {
                let cells = |px: u32| if p.posed { px.div_ceil(CELL_PX) } else { 0 } as usize;
                [cells(p.camera.width), cells(p.camera.height)]
            })
            .collect();
        let blank: Vec<Vec<bool>> = sizes.iter().map(|[w, h]| vec![false; w * h]).collect();
        Self {
            cells: sizes.iter().map(|[w, h]| w * h).sum(),
            sizes,
            claimed: blank.clone(),
            covered: blank,
            claims: Vec::new(),
            covered_cells: 0,
        }
    }

    /// The cells of image `image` whose centres lie on a texel of `patch`'s
    /// flat square that `shown` marks, the square moved by `offset` px. Every
    /// texel, for `None`.
    ///
    /// The square's four corners are projected through the whole camera and
    /// the texels between them placed by the projective map of a plane, so on
    /// a strongly curved lens the edges of a large square are straight here.
    pub(super) fn paint(
        &self,
        photo: &Photo<'_>,
        image: u32,
        patch: &OrientedPatch,
        offset: [f64; 2],
        shown: Option<&[bool]>,
    ) -> Option<Painting> {
        let corner = |s: f64, t: f64| {
            let [x, y] = photo.camera.project(&patch.to_world(s, t).coords)?;
            let cell = f64::from(CELL_PX);
            Some([(x + offset[0]) / cell, (y + offset[1]) / cell])
        };
        // In texel order: the first row is at `t = 1`.
        let corners = [
            corner(-1.0, 1.0)?,
            corner(1.0, 1.0)?,
            corner(1.0, -1.0)?,
            corner(-1.0, -1.0)?,
        ];
        let to_square = square_to_quad(&corners)?.try_inverse()?;
        let [w, h] = self.sizes[image as usize];
        let span = |axis: usize, most: usize| {
            let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
            for c in &corners {
                low = low.min(c[axis]);
                high = high.max(c[axis]);
            }
            let clip = |x: f64| x.clamp(0.0, most as f64) as usize;
            clip(low.floor())..clip(high.ceil())
        };
        let mut cells = Vec::new();
        for y in span(1, h) {
            for x in span(0, w) {
                let at = to_square * Vector3::new(x as f64 + 0.5, y as f64 + 0.5, 1.0);
                let texel = |v: f64| {
                    let v = v / at.z;
                    (0.0..1.0)
                        .contains(&v)
                        .then(|| ((v * RESOLUTION as f64) as usize).min(RESOLUTION - 1))
                };
                let (Some(col), Some(row)) = (texel(at.x), texel(at.y)) else {
                    continue;
                };
                if shown.is_none_or(|shown| shown[row * RESOLUTION + col]) {
                    cells.push(y * w + x);
                }
            }
        }
        Some((image, cells))
    }

    /// How many cells of `painting` nothing covers.
    pub(super) fn uncovered(&self, painting: &Painting) -> usize {
        let covered = &self.covered[painting.0 as usize];
        painting.1.iter().filter(|&&k| !covered[k]).count()
    }

    /// How many cells of `painting` nothing covers and no claim holds.
    pub(super) fn unclaimed(&self, painting: &Painting) -> usize {
        let image = painting.0 as usize;
        let (covered, claimed) = (&self.covered[image], &self.claimed[image]);
        let free = |k: &&usize| !covered[**k] && !claimed[**k];
        painting.1.iter().filter(free).count()
    }

    /// Cover the cells of `painting`, and return how many were not.
    pub(super) fn cover(&mut self, painting: &Painting) -> usize {
        let covered = &mut self.covered[painting.0 as usize];
        let mut new = 0;
        for &k in &painting.1 {
            new += usize::from(!covered[k]);
            covered[k] = true;
        }
        self.covered_cells += new;
        new
    }

    /// Claim the cells of `painting`.
    pub(super) fn claim(&mut self, painting: &Painting) {
        for &k in &painting.1 {
            self.claimed[painting.0 as usize][k] = true;
            self.claims.push((painting.0, k));
        }
    }

    /// Take every claim off.
    pub(super) fn release(&mut self) {
        for (image, k) in self.claims.drain(..) {
            self.claimed[image as usize][k] = false;
        }
    }

    /// `cells` as a share of all the photographs' cells.
    pub(super) fn share_of(&self, cells: usize) -> f64 {
        cells as f64 / self.cells.max(1) as f64
    }

    /// The share of the photographs that is covered.
    pub(super) fn share(&self) -> f64 {
        self.share_of(self.covered_cells)
    }
}

/// The projective map that takes the unit square's corners `(0, 0)`,
/// `(1, 0)`, `(1, 1)`, `(0, 1)` to `q`, in that order. `None` where three
/// corners are in line.
fn square_to_quad(q: &[[f64; 2]; 4]) -> Option<Matrix3<f64>> {
    let d = |i: usize, j: usize, axis: usize| q[i][axis] - q[j][axis];
    let sum = |axis: usize| q[0][axis] - q[1][axis] + q[2][axis] - q[3][axis];
    let (ax, ay, bx, by) = (d(1, 2, 0), d(1, 2, 1), d(3, 2, 0), d(3, 2, 1));
    let det = ax * by - bx * ay;
    if !(det.is_finite() && det != 0.0) {
        return None;
    }
    let g = (sum(0) * by - bx * sum(1)) / det;
    let h = (ax * sum(1) - sum(0) * ay) / det;
    Some(Matrix3::new(
        d(1, 0, 0) + g * q[1][0],
        d(3, 0, 0) + h * q[3][0],
        q[0][0],
        d(1, 0, 1) + g * q[1][1],
        d(3, 0, 1) + h * q[3][1],
        q[0][1],
        g,
        h,
        1.0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_square_maps_onto_its_four_corners() {
        let quad = [[3.0, 4.0], [20.0, 6.0], [25.0, 31.0], [1.0, 18.0]];
        let map = square_to_quad(&quad).expect("a proper quadrilateral");
        for (corner, at) in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
            .iter()
            .zip(&quad)
        {
            let x = map * Vector3::new(corner[0], corner[1], 1.0);
            assert!((x.x / x.z - at[0]).abs() < 1e-9 && (x.y / x.z - at[1]).abs() < 1e-9);
        }
        assert!(square_to_quad(&[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]).is_none());
    }
}
