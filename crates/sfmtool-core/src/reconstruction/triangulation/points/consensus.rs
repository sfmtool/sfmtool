// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The consensus fit: which of a track's observations agree on one place.
//!
//! Each hypothesis is a place drawn from a minimal sample of the track's own
//! observations -- two rays for a free track, one ray for a direction or a
//! ranged track -- and is scored by how many of the track's observations
//! reproject within the caller's bound of it. The best hypothesis's agreeing
//! observations are then fitted the way the track would be fitted, and the
//! agreement re-read at that fit, so the observations named as disagreeing
//! are the ones the fit over the rest does not explain.
//!
//! See "The consensus fit" in `specs/core/reconstruction/triangulation-rules.md`.

use nalgebra::{UnitQuaternion, Vector3};

use super::{
    bearing, pose_rotation, refine_ranged_direction, ConsensusOptions, Lenses, ObservationSet,
    Track,
};
use crate::numeric::splitmix64;
use crate::reconstruction::triangulation::triangulate_batch;

/// The longest free track whose observation pairs are all tried: 20, whose
/// 190 pairs are fewer than [`CONSENSUS_SAMPLED_PAIRS`]. A longer free track
/// is sampled.
pub const CONSENSUS_EXHAUSTIVE_OBSERVATIONS: usize = 20;

/// How many pairs a free track longer than
/// [`CONSENSUS_EXHAUSTIVE_OBSERVATIONS`] is sampled at, drawn from a stream
/// seeded by the options' seed and the track's own observations.
///
/// With a fraction `m` of the track's observations mismatched, a draw is two
/// agreeing observations with probability about `(1 − m)²`, so all 200 draws
/// miss with probability `(1 − (1 − m)²)²⁰⁰`: about `10⁻³⁹` at `m = 0.4` and
/// `6·10⁻⁹` at `m = 0.7`.
pub const CONSENSUS_SAMPLED_PAIRS: usize = 200;

// Every pair of the longest track tried pair by pair is no more than a sampled
// track draws, so no track tries more places than a sampled one.
const _: () = assert!(
    CONSENSUS_EXHAUSTIVE_OBSERVATIONS * (CONSENSUS_EXHAUSTIVE_OBSERVATIONS - 1) / 2
        <= CONSENSUS_SAMPLED_PAIRS
);

/// How many times the agreement is re-read at the fit over the agreeing
/// observations before the set is taken as it stands.
const CONSENSUS_REREADS: usize = 3;

/// A place a hypothesis or a fit puts a track at.
#[derive(Debug, Clone, Copy)]
enum Place {
    /// A world position.
    Position(Vector3<f64>),
    /// A unit world direction.
    Direction(Vector3<f64>),
}

/// How a track's places are drawn and fitted, read off the rules the track
/// carries.
#[derive(Clone, Copy)]
enum Kind {
    /// Unmarked and unranged: a place from each pair of rays, a fit by the
    /// midpoint solve.
    Free,
    /// Marked, or ranged at an infinite distance: a direction from each ray, a
    /// fit by the mean ray.
    Direction,
    /// Ranged at a finite distance from an origin: a position on each ray at
    /// that distance, a fit by the distance rule's direction refinement.
    Ranged { origin: Vector3<f64>, distance: f64 },
}

/// One track's observations as the agreement test reads them.
struct Reader<'a, 'b> {
    track: &'a Track,
    lenses: Lenses<'b>,
    obs: ObservationSet<'b>,
    /// The world-to-camera rotation of each usable ray's image.
    rotations: Vec<UnitQuaternion<f64>>,
    bound_px: f64,
}

impl Reader<'_, '_> {
    /// How far, in pixels, ray `i`'s observation lands from where `place`
    /// projects in its image; `∞` where the place is behind that camera along
    /// the ray or the camera model does not project it.
    fn residual(&self, i: usize, place: Place) -> f64 {
        let t = self.track;
        let local = match place {
            Place::Position(x) => x - t.centres[i].coords,
            Place::Direction(d) => d,
        };
        // The cheirality rule's own test, so a place the rule would refuse for
        // this observation is not one the observation agrees with.
        if local.dot(&t.dirs[i]) <= 0.0 {
            return f64::INFINITY;
        }
        let k = t.rows[i];
        let image = self.obs.obs_image[k] as usize;
        let c = self.rotations[i] * local;
        let cam = self.lenses.of(image);
        match cam.ray_to_pixel([c.x, c.y, c.z]) {
            Some((u, v)) => {
                let [du, dv] =
                    cam.pixel_offset([self.obs.uv[2 * k], self.obs.uv[2 * k + 1]], [u, v]);
                let r = du.hypot(dv);
                if r.is_finite() {
                    r
                } else {
                    f64::INFINITY
                }
            }
            None => f64::INFINITY,
        }
    }

    /// The rays that agree with `place`, ascending, and the truncated cost
    /// that breaks a tie between two places the same number agree with.
    fn agreement(&self, place: Place) -> (Vec<usize>, f64) {
        let b2 = self.bound_px * self.bound_px;
        let mut agree = Vec::new();
        let mut cost = 0.0;
        for i in 0..self.track.dirs.len() {
            let r = self.residual(i, place);
            if r <= self.bound_px {
                agree.push(i);
                cost += r * r;
            } else {
                cost += b2;
            }
        }
        (agree, cost)
    }

    /// Whether `agree` is a consensus: at least two rays, and more than half
    /// of the track's usable rays.
    fn is_consensus(&self, agree: &[usize]) -> bool {
        agree.len() >= 2 && 2 * agree.len() > self.track.dirs.len()
    }
}

/// The rays of `track` that agree on one place, ascending indexes into its
/// arrays, or `None` where no place is agreed on by a strict majority of its
/// rays, at least two of them.
///
/// `track` has at least two usable rays.
pub(super) fn agreeing(
    track: &Track,
    options: ConsensusOptions,
    lenses: Lenses<'_>,
    obs: ObservationSet<'_>,
) -> Option<Vec<usize>> {
    let n = track.dirs.len();
    debug_assert!(n >= 2, "the consensus is read over two or more rays");
    let reader = Reader {
        track,
        lenses,
        obs,
        rotations: track
            .rows
            .iter()
            .map(|&k| pose_rotation(obs, obs.obs_image[k] as usize))
            .collect(),
        bound_px: options.bound_px(),
    };
    let kind = match track.distance {
        Some(at) if at.distance.is_finite() => Kind::Ranged {
            origin: Vector3::new(at.origin[0], at.origin[1], at.origin[2]),
            distance: at.distance,
        },
        Some(_) => Kind::Direction,
        None if track.marked => Kind::Direction,
        None => Kind::Free,
    };

    // The best hypothesis: the most rays agreeing, then the lowest truncated
    // cost, then the first drawn.
    let mut best: Option<(Vec<usize>, f64, Place)> = None;
    let mut consider = |place: Place| {
        let (agree, cost) = reader.agreement(place);
        let better = match &best {
            None => true,
            Some((b, c, _)) => agree.len() > b.len() || (agree.len() == b.len() && cost < *c),
        };
        if better {
            best = Some((agree, cost, place));
        }
    };
    match kind {
        Kind::Free => {
            if n <= CONSENSUS_EXHAUSTIVE_OBSERVATIONS {
                for a in 0..n {
                    for b in a + 1..n {
                        consider(pair_place(track, a, b));
                    }
                }
            } else {
                let mut state = track_seed(track, obs, options.seed());
                for _ in 0..CONSENSUS_SAMPLED_PAIRS {
                    let a = (splitmix64(&mut state) % n as u64) as usize;
                    let mut b = (splitmix64(&mut state) % (n as u64 - 1)) as usize;
                    if b >= a {
                        b += 1;
                    }
                    consider(pair_place(track, a.min(b), a.max(b)));
                }
            }
        }
        Kind::Direction => {
            for d in &track.dirs {
                consider(Place::Direction(*d));
            }
        }
        Kind::Ranged { origin, distance } => {
            for i in 0..n {
                for x in on_sphere(track, i, origin, distance) {
                    consider(Place::Position(x));
                }
            }
        }
    }
    let (mut agree, _, mut place) = best?;
    if !reader.is_consensus(&agree) {
        return None;
    }
    // Re-read the agreement at the fit over the agreeing rays, so the rays
    // left out are the ones that fit does not explain rather than the ones
    // one sampled place happened not to.
    for _ in 0..CONSENSUS_REREADS {
        place = fit(&reader, &agree, kind, place);
        let (again, _) = reader.agreement(place);
        if again == agree || !reader.is_consensus(&again) {
            break;
        }
        agree = again;
    }
    Some(agree)
}

/// The place rays `a` and `b` of `track` meet: the midpoint of their closest
/// approach where that lies ahead of both cameras, and otherwise the direction
/// half way between them, which is what two rays that do not meet ahead of
/// their cameras agree on.
fn pair_place(track: &Track, a: usize, b: usize) -> Place {
    let (ca, da) = (track.centres[a].coords, track.dirs[a]);
    let (cb, db) = (track.centres[b].coords, track.dirs[b]);
    let w0 = ca - cb;
    let cos = da.dot(&db);
    let denom = 1.0 - cos * cos;
    if denom > 1e-12 {
        let d = da.dot(&w0);
        let e = db.dot(&w0);
        let s = (cos * e - d) / denom;
        let t = (e - cos * d) / denom;
        let x = ((ca + da * s) + (cb + db * t)) * 0.5;
        if s > 0.0 && t > 0.0 && x.iter().all(|c| c.is_finite()) {
            return Place::Position(x);
        }
    }
    let mid = da + db;
    let norm = mid.norm();
    Place::Direction(if norm > 1e-12 { mid / norm } else { da })
}

/// The positions on ray `i` of `track`, ahead of its camera, at `distance`
/// from `origin`: none, one or two.
fn on_sphere(track: &Track, i: usize, origin: Vector3<f64>, distance: f64) -> Vec<Vector3<f64>> {
    let c = track.centres[i].coords;
    let d = track.dirs[i];
    let oc = c - origin;
    let half_b = d.dot(&oc);
    let disc = half_b * half_b - (oc.norm_squared() - distance * distance);
    if disc.is_nan() || disc < 0.0 {
        return Vec::new();
    }
    let root = disc.sqrt();
    [-half_b - root, -half_b + root]
        .into_iter()
        .filter(|&s| s > 0.0)
        .map(|s| c + d * s)
        .collect()
}

/// The place the track's own fit gives the rays `agree` selects, from `start`,
/// the place the agreement was last read at.
fn fit(reader: &Reader<'_, '_>, agree: &[usize], kind: Kind, start: Place) -> Place {
    let track = reader.track;
    match kind {
        Kind::Direction => {
            let dirs: Vec<Vector3<f64>> = agree.iter().map(|&i| track.dirs[i]).collect();
            let b = bearing(&dirs);
            Place::Direction(Vector3::new(b[0], b[1], b[2]))
        }
        Kind::Free => {
            let dirs: Vec<Vector3<f64>> = agree.iter().map(|&i| track.dirs[i]).collect();
            let centres: Vec<_> = agree.iter().map(|&i| track.centres[i]).collect();
            let tri = triangulate_batch(&dirs, &centres, &[0, dirs.len()])
                .expect("the agreeing directions and centres are taken at the same rays");
            let p = tri[0].point.coords;
            if tri[0].in_front_of_all_cameras && p.iter().all(|c| c.is_finite()) {
                Place::Position(p)
            } else {
                let b = bearing(&dirs);
                Place::Direction(Vector3::new(b[0], b[1], b[2]))
            }
        }
        Kind::Ranged { origin, distance } => {
            let from = match start {
                Place::Position(x) => x - origin,
                Place::Direction(d) => d,
            };
            let norm = from.norm();
            if !(norm > 0.0 && norm.is_finite()) {
                return start;
            }
            let rows: Vec<usize> = agree.iter().map(|&i| track.rows[i]).collect();
            let d = refine_ranged_direction(
                reader.lenses,
                reader.obs,
                &rows,
                origin,
                distance,
                from / norm,
            );
            Place::Position(origin + d * distance)
        }
    }
}

/// The start of a long track's sampling stream: the options' seed mixed with
/// the track's own observations, so a track is sampled the same way whatever
/// its position among the tracks of a call and whichever thread reads it.
fn track_seed(track: &Track, obs: ObservationSet<'_>, seed: u64) -> u64 {
    let mut h = seed ^ 0xC0_75E7_5005_u64;
    for &k in &track.rows {
        for v in [
            u64::from(obs.obs_image[k]),
            obs.uv[2 * k].to_bits(),
            obs.uv[2 * k + 1].to_bits(),
        ] {
            h = splitmix64(&mut (h ^ v));
        }
    }
    h
}

#[cfg(test)]
mod tests;
