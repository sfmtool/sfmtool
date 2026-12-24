// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Triangulating every point of a track set from its own observations at one
//! geometry, and deciding per track what those observations support.
//!
//! [`super::triangulate_batch`] answers where a track's rays come closest and
//! how well the depth was observed. It does not say whether
//! that answer should be used. Whether a track with parallel rays is a bearing,
//! whether a point behind a camera is demoted now or left for a later trim and
//! whether that demotion reads the track or the one observation that failed,
//! whether a single observation still carries a direction, whether the rays ask
//! for a depth at all at a stated noise level, and whether a fresh estimate has
//! to reproject inside a bound before it counts are the caller's rules. This module holds them once, as options with an off position, so a
//! caller states its policy and the arithmetic is shared. With every option off
//! the operation is the batch triangulation solve.
//!
//! See `specs/core/reconstruction/triangulation-rules.md` for the design.

use nalgebra::{Matrix2, Matrix2x3, Point3, Quaternion, UnitQuaternion, Vector2, Vector3};
use rayon::prelude::*;

use super::point_or_bearing::{
    bearing_score, is_finite, observed_ray, DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD,
};
use super::triangulate_batch;
use crate::camera::CameraIntrinsics;
use crate::numeric::median_in_place;

/// The direction a track with no usable ray at all falls back to: the camera
/// convention's forward direction.
pub const FALLBACK_DIRECTION: [f64; 3] = [0.0, 0.0, -1.0];

/// What a track with fewer than two usable observations becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FewObservations {
    /// The estimate is `NaN`: the track is not observed at this geometry. This
    /// is the off position.
    #[default]
    Absent,
    /// Its single ray is its direction, or [`FALLBACK_DIRECTION`] where it has
    /// none.
    Bearing,
}

/// A ranged track's distance and the world origin it is measured from.
///
/// The origin is a world position at the geometry the caller is estimating
/// under: a caller whose origin is a camera centre resolves that centre from
/// its own poses before the call, so this operation reads one geometry and
/// nothing about how the origin was arrived at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointDistance {
    /// Distance from [`Self::origin`], in scene units. `+∞` is a direction, and
    /// any value that is not strictly positive -- `NaN` included -- says the
    /// track is not ranged, which is the rule's off position per track.
    pub distance: f64,
    /// The world point the distance is measured from.
    pub origin: [f64; 3],
}

impl PointDistance {
    /// The entry of a track the distance rule does not apply to.
    pub const NONE: Self = Self {
        distance: f64::NAN,
        origin: [f64::NAN; 3],
    };

    /// Whether this entry constrains its track.
    #[inline]
    fn is_ranged(&self) -> bool {
        self.distance > 0.0
    }
}

/// The likelihood rule: the point-or-bearing test at a stated noise level.
///
/// Each track's observations are weighted through [`observed_ray`] at
/// [`Self::sigma_px`] and scored with [`bearing_score`]. A track that
/// [`is_finite`] does not call finite at [`Self::threshold`], and whose bearing
/// lies in front of every camera observing it, has NO DEPTH and becomes that
/// bearing. See "Rules" in `specs/core/reconstruction/triangulation-rules.md`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LikelihoodRule {
    /// The per-axis pixel noise the rays are weighted by. Finite and positive.
    pub sigma_px: f64,
    /// The score a track has to reach to be finite.
    pub threshold: f64,
}

impl LikelihoodRule {
    /// The rule at `sigma_px` and the default threshold,
    /// [`DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD`].
    pub fn at(sigma_px: f64) -> Self {
        Self {
            sigma_px,
            threshold: DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD,
        }
    }
}

/// Which of a track's observations its fit reads.
///
/// [`PointFit::AllObservations`] is the default and the off position: every
/// usable observation is read, as the operation always has. Under
/// [`PointFit::Consensus`] a track is first narrowed to the observations most
/// of it agree on, and every rule under `few` reads that narrowed track. See
/// "The consensus fit" in `specs/core/reconstruction/triangulation-rules.md`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum PointFit {
    /// Every usable observation of the track is read.
    #[default]
    AllObservations,
    /// The observations that agree on one place, a strict majority of the
    /// track's usable observations, are read; the others are reported as
    /// disagreeing. Reading it needs the observation form, since agreement is
    /// measured in pixels through the camera model.
    Consensus(ConsensusOptions),
}

/// How the consensus fit decides which observations agree.
///
/// The bound is checked when the options are made, so an instance always holds
/// a usable one and no call that reads it can be handed a bad bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsensusOptions {
    bound_px: f64,
    seed: u64,
}

impl ConsensusOptions {
    /// The consensus fit at `bound_px`, the reprojection distance in pixels
    /// within which an observation agrees with a place, and seed 0.
    ///
    /// # Errors
    ///
    /// [`ConsensusOptionsError::Bound`] where `bound_px` is not finite and
    /// positive.
    pub fn new(bound_px: f64) -> Result<Self, ConsensusOptionsError> {
        if !(bound_px.is_finite() && bound_px > 0.0) {
            return Err(ConsensusOptionsError::Bound(bound_px));
        }
        Ok(Self { bound_px, seed: 0 })
    }

    /// The same options with `seed`, which picks the pairs a track of more
    /// than [`CONSENSUS_EXHAUSTIVE_OBSERVATIONS`] observations is sampled at.
    pub fn with_seed(self, seed: u64) -> Self {
        Self { seed, ..self }
    }

    /// The reprojection distance in pixels within which an observation agrees
    /// with a place.
    pub fn bound_px(&self) -> f64 {
        self.bound_px
    }

    /// The seed the pair sampling of a long track starts from.
    pub fn seed(&self) -> u64 {
        self.seed
    }
}

/// Why [`ConsensusOptions::new`] refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConsensusOptionsError {
    /// The bound is not a finite, positive number of pixels.
    Bound(f64),
}

impl std::fmt::Display for ConsensusOptionsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConsensusOptionsError::Bound(b) => write!(
                f,
                "the consensus bound must be a finite, positive number of pixels, got {}",
                crate::readable::Readable(*b)
            ),
        }
    }
}

impl std::error::Error for ConsensusOptionsError {}

/// The rules a track is judged by, each with an off position.
///
/// [`PointRules::default`] is every rule off, which makes the operation the
/// batch triangulation solve.
#[derive(Debug, Clone, Copy, Default)]
pub struct PointRules<'a> {
    /// The distance rule: one entry per track holding the distance the track
    /// sits at from a world origin, with [`PointDistance::NONE`] for the tracks
    /// it says nothing about. `None` is off. A ranged track is not solved for a
    /// position: the distance is the caller's, and what comes back is the
    /// direction from the origin that best explains the track's pixels at this
    /// geometry, carried at that distance. Reading it needs the observation
    /// form.
    pub distance: Option<&'a [PointDistance]>,
    /// The angular floor, in radians. A track whose widest ray pair subtends
    /// less than this is thin. `None` is off.
    pub floor_rad: Option<f64>,
    /// The likelihood rule: a track whose rays ask for no depth at the rule's
    /// noise level becomes the bearing the test fits. `None` is off. Reading it
    /// needs the observation form, since a ray's noise weight comes from its
    /// pixel through the camera model.
    pub likelihood: Option<LikelihoodRule>,
    /// Demote a solved point that lands behind any camera observing it. Off,
    /// the point is kept and the in-front flag is reported.
    pub cheirality: bool,
    /// Read a cheirality failure per observation rather than per track: where
    /// the observations that see the solved point behind them are a strict
    /// minority of the track's usable observations, drop them, solve again on
    /// the survivors, and read the rules over the reduced track. Off, one
    /// observation behind the point demotes the whole track. Needs
    /// [`Self::cheirality`] on, which is the rule this one reads.
    pub prune_behind: bool,
    /// The pixel bound a fresh estimate has to reproject inside of. `None` is
    /// off. Reading it needs the observation form.
    pub bar_px: Option<f64>,
    /// What a track with fewer than two usable observations becomes.
    pub few: FewObservations,
    /// Which of a track's observations its fit reads: every usable one, the
    /// default, or those most of the track agree on. The consensus fit reads
    /// pixels, so the ray form, which carries none, reads every observation
    /// whatever this says, as it ignores [`Self::bar_px`].
    pub fit: PointFit,
}

/// Which rule decided a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PointVerdict {
    /// The rays were solved and every rule in force admitted the result.
    Finite = 0,
    /// The caller marked the track a direction, so it was not solved.
    Marked = 1,
    /// The widest ray pair subtends less than the floor.
    Thin = 2,
    /// The solved point lands behind a camera that observes it.
    Behind = 3,
    /// The median observation reprojects past the bar.
    OverBar = 4,
    /// Fewer than two usable observations.
    Few = 5,
    /// A minority of the track's observations saw the solved point behind them
    /// and were dropped; the solve over the survivors was admitted.
    FinitePruned = 6,
    /// The caller ranged the track, so its distance was kept and only its
    /// direction was read from the observations.
    Ranged = 7,
    /// The point-or-bearing test at the likelihood rule's noise level found no
    /// depth in the rays.
    NoDepth = 8,
    /// Under the consensus fit, no place is agreed on by a strict majority of
    /// the track's usable observations, at least two of them.
    NoConsensus = 9,
}

impl PointVerdict {
    /// The verdict's wire code, the value the bindings hand to Python.
    pub fn code(self) -> u8 {
        self as u8
    }

    /// The verdict in the words a reader is shown, as the tail of a sentence
    /// about one point: "Retriangulated point 42 in run_a: `finite`".
    ///
    /// Held here rather than at each display, so the viewer's status line, the
    /// Action Log and the wire say the same word about the same answer.
    pub fn label(self) -> &'static str {
        match self {
            PointVerdict::Finite => "finite",
            PointVerdict::FinitePruned => "finite, on the observations that agree",
            PointVerdict::Marked => "at infinity",
            PointVerdict::Ranged => "at its held distance",
            PointVerdict::Thin => "too thin to place, so at infinity",
            PointVerdict::NoDepth => "no depth in its rays at the noise level, so at infinity",
            PointVerdict::Behind => "behind a camera that sees it, so at infinity",
            PointVerdict::OverBar => "past the reprojection bar, so at infinity",
            PointVerdict::Few => "too few observations to place, so left where it was",
            PointVerdict::NoConsensus => {
                "no place most of its observations agree on, so left where it was"
            }
        }
    }
}

/// How many tracks each rule took, and what the finite ones look like.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PointCensus {
    /// Tracks the operation was given.
    pub seen: usize,
    /// Tracks solved and admitted.
    pub finite: usize,
    /// Tracks the caller had already marked directions.
    pub marked: usize,
    /// Tracks the caller ranged, whose direction alone was read.
    pub ranged: usize,
    /// Tracks refused by the floor.
    pub thin: usize,
    /// Tracks the likelihood rule found no depth in.
    pub no_depth: usize,
    /// Tracks refused by cheirality.
    pub behind: usize,
    /// Tracks refused by the reprojection bar.
    pub over_bar: usize,
    /// Tracks with fewer than two usable observations.
    pub few: usize,
    /// Tracks the cheirality prune rescued: a minority of their observations
    /// was dropped and the reduced solve was admitted. Disjoint from
    /// [`Self::finite`], so the finite population is the two together and
    /// [`Self::seen`] stays the sum of every bucket.
    pub finite_pruned: usize,
    /// Observations the cheirality prune dropped, summed over those tracks.
    pub pruned_obs: usize,
    /// Tracks the consensus fit found no place a majority of their
    /// observations agree on.
    pub no_consensus: usize,
    /// Observations the consensus fit found disagreeing with the place the
    /// rest of their track agrees on, summed over every track.
    pub disagreeing_obs: usize,
    /// Median widest-pair angle of the finite tracks, in degrees; `None` where
    /// nothing came back finite or the floor was off.
    pub triangulation_angle_median_deg: Option<f64>,
}

impl PointCensus {
    /// The one verdict a census over a single track describes, or `None` where
    /// it describes more or fewer than one.
    ///
    /// What a caller that solved one point reads instead of picking the census
    /// apart: every bucket but one is zero, and this is the one.
    pub fn sole_verdict(&self) -> Option<PointVerdict> {
        let buckets = [
            (self.finite, PointVerdict::Finite),
            (self.finite_pruned, PointVerdict::FinitePruned),
            (self.marked, PointVerdict::Marked),
            (self.ranged, PointVerdict::Ranged),
            (self.thin, PointVerdict::Thin),
            (self.no_depth, PointVerdict::NoDepth),
            (self.behind, PointVerdict::Behind),
            (self.over_bar, PointVerdict::OverBar),
            (self.few, PointVerdict::Few),
            (self.no_consensus, PointVerdict::NoConsensus),
        ];
        let mut sole = None;
        for (count, verdict) in buckets {
            match count {
                0 => {}
                1 if sole.is_none() => sole = Some(verdict),
                _ => return None,
            }
        }
        sole
    }
}

/// What the operation decided, one entry per track in the caller's own order.
#[derive(Debug, Clone, PartialEq)]
pub struct TriangulatedPoints {
    /// `(x, y, z, w)` per track. `w = 1` is a position, `w = 0` a unit bearing,
    /// and every component is `NaN` for an absent track.
    pub xyzw: Vec<[f64; 4]>,
    /// One verdict per track.
    pub verdicts: Vec<PointVerdict>,
    /// Whether the solved point lay in front of every observing camera the
    /// estimate was kept on. False for a track that was never solved; for a
    /// pruned track it reads the survivors.
    pub in_front: Vec<bool>,
    /// One flag per observation the caller gave, true where the cheirality
    /// prune dropped that observation from its track. All false with
    /// [`PointRules::prune_behind`] off. An observation whose ray was not
    /// usable is not flagged: it was dropped before any rule was read.
    pub pruned: Vec<bool>,
    /// One flag per observation the caller gave, true where the consensus fit
    /// found that observation disagreeing with the place the rest of its track
    /// agrees on, and so left it out of every rule the track was read by. All
    /// false under [`PointFit::AllObservations`], and for a track with no
    /// consensus, which has no place to disagree with.
    pub disagreeing: Vec<bool>,
    /// The counts behind those verdicts.
    pub census: PointCensus,
}

/// Unit world rays and matching camera centres, flattened CSR-style over tracks.
#[derive(Debug, Clone, Copy)]
pub struct RaySet<'a> {
    /// World-space rays, three components per observation.
    pub dirs: &'a [f64],
    /// Matching camera centres, three components per observation.
    pub centres: &'a [f64],
    /// `n_track + 1` CSR boundaries into those arrays.
    pub offsets: &'a [usize],
}

/// Pixels with the geometry they were seen through.
#[derive(Debug, Clone, Copy)]
pub struct ObservationSet<'a> {
    /// `n_obs * 2` observed pixels.
    pub uv: &'a [f64],
    /// `n_obs` image index per observation.
    pub obs_image: &'a [u32],
    /// `n_obs` track index per observation.
    pub obs_point: &'a [u32],
    /// `n_img * 4` world-to-camera rotations, WXYZ.
    pub quats_wxyz: &'a [f64],
    /// `n_img * 3` world-to-camera translations.
    pub translations: &'a [f64],
    /// How many tracks the result indexes.
    pub n_tracks: usize,
}

/// One track's rays and the state it came in with.
struct Track {
    /// Index into the caller's own track order.
    slot: usize,
    /// The track's usable world rays.
    dirs: Vec<Vector3<f64>>,
    /// The matching camera centres.
    centres: Vec<Point3<f64>>,
    /// The observation index of each usable ray, for the reprojection bar.
    rows: Vec<usize>,
    /// The ray and noise weight [`observed_ray`] gives each usable ray, `None`
    /// where it declines the pixel; empty with the likelihood rule off.
    weighted: Vec<Option<(Vector3<f64>, Matrix2x3<f64>)>>,
    /// Whether the caller marked this track a direction.
    marked: bool,
    /// The distance and origin the caller ranged this track at, where it did.
    distance: Option<PointDistance>,
    /// Observation rows the consensus fit found disagreeing, in increasing
    /// order; they are no longer in the arrays above.
    disagreeing: Vec<usize>,
    /// Whether the consensus fit found no place a majority agrees on.
    no_consensus: bool,
}

impl Track {
    /// A track of `slot` with no ray yet.
    fn open(slot: usize, marked: bool, distance: Option<PointDistance>) -> Self {
        Track {
            slot,
            dirs: Vec::new(),
            centres: Vec::new(),
            rows: Vec::new(),
            weighted: Vec::new(),
            marked,
            distance,
            disagreeing: Vec::new(),
            no_consensus: false,
        }
    }

    /// Keep only the rays `keep` lists, ascending indexes into the arrays,
    /// and record the rows of the others as disagreeing.
    fn keep_only(&mut self, keep: &[usize]) {
        let mut kept = 0;
        let mut disagreeing = Vec::new();
        for i in 0..self.dirs.len() {
            if keep.get(kept) == Some(&i) {
                self.dirs[kept] = self.dirs[i];
                self.centres[kept] = self.centres[i];
                self.rows[kept] = self.rows[i];
                if !self.weighted.is_empty() {
                    self.weighted[kept] = self.weighted[i];
                }
                kept += 1;
            } else {
                disagreeing.push(self.rows[i]);
            }
        }
        self.dirs.truncate(kept);
        self.centres.truncate(kept);
        self.rows.truncate(kept);
        if !self.weighted.is_empty() {
            self.weighted.truncate(kept);
        }
        self.disagreeing = disagreeing;
    }
}

/// Triangulate every track of a ray set.
///
/// `marks` is the incoming direction flag per track; `None` is the rule off.
/// The reprojection bar needs pixels and a camera and is ignored in this form.
pub fn triangulate_points_from_rays(
    rays: RaySet<'_>,
    marks: Option<&[bool]>,
    rules: PointRules<'_>,
) -> TriangulatedPoints {
    assert_eq!(
        rays.dirs.len(),
        rays.centres.len(),
        "dirs and centres must have equal length"
    );
    let n_tracks = rays.offsets.len().saturating_sub(1);
    if let Some(m) = marks {
        assert_eq!(m.len(), n_tracks, "marks must have one entry per track");
    }
    check_distances(rules.distance, n_tracks, false);
    assert!(
        rules.likelihood.is_none(),
        "the likelihood rule weights rays by their pixels and needs the observation form"
    );
    let tracks: Vec<Track> = (0..n_tracks)
        .map(|t| {
            let (lo, hi) = (rays.offsets[t], rays.offsets[t + 1]);
            let mut dirs = Vec::with_capacity(hi - lo);
            let mut centres = Vec::with_capacity(hi - lo);
            let mut rows = Vec::with_capacity(hi - lo);
            for r in lo..hi {
                let d = Vector3::new(rays.dirs[3 * r], rays.dirs[3 * r + 1], rays.dirs[3 * r + 2]);
                if !d.x.is_finite() || !d.y.is_finite() || !d.z.is_finite() {
                    continue;
                }
                dirs.push(d);
                centres.push(Point3::new(
                    rays.centres[3 * r],
                    rays.centres[3 * r + 1],
                    rays.centres[3 * r + 2],
                ));
                rows.push(r);
            }
            Track {
                dirs,
                centres,
                rows,
                ..Track::open(
                    t,
                    marks.is_some_and(|m| m[t]),
                    distance_entry(rules.distance, t),
                )
            }
        })
        .collect();
    decide(tracks, n_tracks, rays.dirs.len() / 3, None, rules)
}

/// Triangulate every track of an observation set, building the world rays
/// through `cam` and the observing image's pose. A set whose images were taken
/// through several cameras goes through `triangulate_points_through_cameras`.
///
/// The world ray of an observation is `R⁻¹ · pixel_to_ray(u, v)` and its camera
/// centre `-R⁻¹ t`, with `R` the image's world-to-camera rotation. An
/// observation whose ray is not finite is dropped from its track before any rule
/// is read.
pub fn triangulate_points_from_observations(
    cam: &CameraIntrinsics,
    obs: ObservationSet<'_>,
    marks: Option<&[bool]>,
    rules: PointRules<'_>,
) -> TriangulatedPoints {
    let lenses = Lenses {
        cameras: std::slice::from_ref(cam),
        image_camera: None,
    };
    from_observations(lenses, obs, marks, rules)
}

/// [`triangulate_points_from_observations`] over images taken through several
/// cameras.
///
/// `image_camera` holds, per image, the index into `cameras` of the camera that
/// took it, so each observation's ray is `pixel_to_ray` through its own lens,
/// and its likelihood-rule weight reads that lens's projection derivative. A
/// caller whose images carry intrinsic adjustments passes an
/// [`ImageIntrinsicsList`](crate::camera::ImageIntrinsicsList), so each
/// observation is read through its image's intrinsics.
pub(crate) fn triangulate_points_through_cameras(
    cameras: &[CameraIntrinsics],
    image_camera: &[u32],
    obs: ObservationSet<'_>,
    marks: Option<&[bool]>,
    rules: PointRules<'_>,
) -> TriangulatedPoints {
    assert_eq!(
        image_camera.len(),
        obs.quats_wxyz.len() / 4,
        "image_camera must have one entry per image"
    );
    let lenses = Lenses {
        cameras,
        image_camera: Some(image_camera),
    };
    from_observations(lenses, obs, marks, rules)
}

/// The camera each image of an observation set was taken through.
#[derive(Clone, Copy)]
struct Lenses<'a> {
    cameras: &'a [CameraIntrinsics],
    /// Per image, the index into `cameras`; `None` is every image through the
    /// first.
    image_camera: Option<&'a [u32]>,
}

impl<'a> Lenses<'a> {
    /// The camera that took image `image`.
    #[inline]
    fn of(&self, image: usize) -> &'a CameraIntrinsics {
        match self.image_camera {
            Some(ic) => &self.cameras[ic[image] as usize],
            None => &self.cameras[0],
        }
    }
}

/// The observation form's body, shared by the one-camera and the per-image
/// entry points.
fn from_observations(
    lenses: Lenses<'_>,
    obs: ObservationSet<'_>,
    marks: Option<&[bool]>,
    rules: PointRules<'_>,
) -> TriangulatedPoints {
    let n_obs = obs.obs_image.len();
    assert_eq!(obs.obs_point.len(), n_obs, "obs_image/obs_point mismatch");
    assert_eq!(obs.uv.len(), n_obs * 2, "uv must be n_obs * 2");
    if let Some(m) = marks {
        assert_eq!(m.len(), obs.n_tracks, "marks must have one entry per track");
    }
    check_distances(rules.distance, obs.n_tracks, true);
    if let Some(l) = rules.likelihood {
        assert!(
            l.sigma_px.is_finite() && l.sigma_px > 0.0,
            "the likelihood rule's sigma_px must be finite and positive, got {}",
            crate::readable::Readable(l.sigma_px)
        );
    }
    let n_img = obs.quats_wxyz.len() / 4;
    assert_eq!(
        obs.translations.len(),
        n_img * 3,
        "translations must be n_img * 3"
    );
    let inv: Vec<UnitQuaternion<f64>> = (0..n_img)
        .map(|i| pose_rotation(obs, i).inverse())
        .collect();
    let centres: Vec<Point3<f64>> = (0..n_img)
        .map(|i| {
            let t = i * 3;
            Point3::from(
                -(inv[i]
                    * Vector3::new(
                        obs.translations[t],
                        obs.translations[t + 1],
                        obs.translations[t + 2],
                    )),
            )
        })
        .collect();

    // Tracks are grouped by a stable sort of the track index, so a track's rays
    // are accumulated in the order the caller listed them.
    let mut order: Vec<usize> = (0..n_obs).collect();
    order.sort_by_key(|&k| obs.obs_point[k]);

    let mut named = vec![false; obs.n_tracks];
    let mut tracks: Vec<Track> = Vec::new();
    let mut prev: Option<u32> = None;
    for &k in &order {
        let p = obs.obs_point[k];
        if prev != Some(p) {
            named[p as usize] = true;
            tracks.push(Track::open(
                p as usize,
                marks.is_some_and(|m| m[p as usize]),
                distance_entry(rules.distance, p as usize),
            ));
            prev = Some(p);
        }
        let i = obs.obs_image[k] as usize;
        // A keypoint the lens maps no ray to casts none.
        let Some(d) = lenses.of(i).pixel_to_ray(obs.uv[2 * k], obs.uv[2 * k + 1]) else {
            continue;
        };
        let world = inv[i] * Vector3::new(d[0], d[1], d[2]);
        if !world.x.is_finite() || !world.y.is_finite() || !world.z.is_finite() {
            continue;
        }
        let last = tracks.last_mut().expect("a group was opened");
        last.dirs.push(world);
        last.centres.push(centres[i]);
        last.rows.push(k);
        if let Some(l) = rules.likelihood {
            let r = observed_ray(
                lenses.of(i),
                &pose_rotation(obs, i),
                [obs.uv[2 * k], obs.uv[2 * k + 1]],
                l.sigma_px,
            );
            last.weighted.push(r.map(|r| (r.dir, r.weight)));
        }
    }
    // A track no observation names has no usable ray, so it is a `few` track.
    for (slot, seen) in named.iter().enumerate() {
        if !seen {
            tracks.push(Track::open(
                slot,
                marks.is_some_and(|m| m[slot]),
                distance_entry(rules.distance, slot),
            ));
        }
    }
    decide(tracks, obs.n_tracks, n_obs, Some((lenses, obs)), rules)
}

/// The distance entry of one track, or `None` where the rule says nothing about
/// it.
fn distance_entry(distances: Option<&[PointDistance]>, slot: usize) -> Option<PointDistance> {
    distances.map(|r| r[slot]).filter(PointDistance::is_ranged)
}

/// Check the distance rule's shape, and that the form it was handed can read it.
///
/// The rule minimizes a reprojection residual, so it needs pixels and a camera:
/// a ray set carries neither, and asking for the rule there is refused rather
/// than accepted and ignored.
fn check_distances(distances: Option<&[PointDistance]>, n_tracks: usize, observation_form: bool) {
    let Some(r) = distances else { return };
    assert_eq!(
        r.len(),
        n_tracks,
        "the distance rule must have one entry per track"
    );
    assert!(
        observation_form || !r.iter().any(PointDistance::is_ranged),
        "the distance rule reads pixels and needs the observation form"
    );
}

/// A rule that decides a track without solving it.
#[derive(Clone, Copy)]
enum Early {
    /// Fewer than two usable rays.
    Few,
    /// The caller had already marked it a direction.
    Marked,
    /// Its widest ray pair is inside the floor.
    Thin,
    /// The likelihood rule found no depth in its rays; the bearing it fits.
    NoDepth(Vector3<f64>),
    /// The consensus fit found no place a majority of its rays agree on.
    NoConsensus,
}

/// What the solve, and the rules read after it, made of one open track.
struct Solved {
    /// The rule that decided the track.
    verdict: PointVerdict,
    /// The estimate: `w = 1` a position, `w = 0` a bearing.
    value: [f64; 4],
    /// Whether every observation the estimate was kept on sees it in front.
    front: bool,
    /// Observation rows the cheirality prune dropped, in the caller's own
    /// observation indexing and in increasing order.
    pruned: Vec<usize>,
    /// The widest-pair cosine of the surviving rays, where a prune re-read the
    /// floor over them. `None` leaves the full track's own cosine standing.
    cos_widest: Option<f64>,
}

/// The likelihood rule's verdict on the rays `keep` selects of a track (every
/// one for `None`): the bearing the test fits, where it finds no depth and that
/// bearing lies in front of every camera observing the track, and `None`
/// otherwise.
///
/// A track with fewer than two weighted rays is not scored, and so not decided
/// here. Neither is one whose bearing is behind an observing camera: that
/// bearing describes no sighting there, so the track goes on to the solve and
/// the rules under it, as it would with the rule off.
fn no_depth_bearing(
    track: &Track,
    keep: Option<&[usize]>,
    rule: LikelihoodRule,
) -> Option<Vector3<f64>> {
    let n = track.weighted.len();
    let mut dirs = Vec::with_capacity(n);
    let mut centres = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut push = |i: usize| {
        if let Some((d, w)) = track.weighted[i] {
            dirs.push(d);
            centres.push(track.centres[i]);
            weights.push(w);
        }
    };
    match keep {
        Some(ix) => ix.iter().for_each(|&i| push(i)),
        None => (0..n).for_each(push),
    }
    let score = bearing_score(&dirs, &centres, &weights)
        .expect("a direction, a centre and a weight pushed together per ray")?;
    (!is_finite(&score, rule.threshold) && score.bearing_in_front_of_all_cameras)
        .then_some(score.bearing)
}

/// The shared decision pass over prepared tracks.
///
/// `n_obs` is how many observations the caller handed in, which is the length
/// of the per-observation prune mask.
fn decide(
    mut tracks: Vec<Track>,
    n_tracks: usize,
    n_obs: usize,
    reproject: Option<(Lenses<'_>, ObservationSet<'_>)>,
    rules: PointRules<'_>,
) -> TriangulatedPoints {
    let mut xyzw = vec![[f64::NAN; 4]; n_tracks];
    let mut verdicts = vec![PointVerdict::Few; n_tracks];
    let mut in_front = vec![false; n_tracks];
    let mut pruned = vec![false; n_obs];
    let mut disagreeing = vec![false; n_obs];

    // The consensus fit narrows each track to the rays that agree before any
    // rule under `few` reads it, so every one of them reads the narrowed track.
    // It reads pixels, so the ray form, which carries none, skips it.
    if let (PointFit::Consensus(options), Some((lenses, obs))) = (rules.fit, reproject) {
        tracks.par_iter_mut().for_each(|t| {
            if t.dirs.len() < 2 {
                return;
            }
            match consensus::agreeing(t, options, lenses, obs) {
                Some(keep) => t.keep_only(&keep),
                None => t.no_consensus = true,
            }
        });
    }
    let tracks = &tracks[..];

    // The widest pair is read once, here, and only where the floor asks for it:
    // it costs O(K²) in the track's observation count, and a caller with the
    // floor off has not asked for that pass.
    let early: Vec<(Option<Early>, Option<f64>)> = tracks
        .par_iter()
        .map(|t| {
            if t.dirs.len() < 2 {
                return (Some(Early::Few), None);
            }
            if t.no_consensus {
                return (Some(Early::NoConsensus), None);
            }
            // A ranged track's distance is the caller's statement about it and
            // outranks both its incoming mark and the floor: it goes to the
            // solve, whose result is only the starting direction the distance rule
            // refines from.
            if t.distance.is_some() {
                return (None, None);
            }
            if t.marked {
                return (Some(Early::Marked), None);
            }
            let widest = rules.floor_rad.map(f64::cos).map(|c| {
                let m = smallest_pairwise_cosine(&t.dirs);
                (m > c, m)
            });
            if let Some((true, m)) = widest {
                return (Some(Early::Thin), Some(m));
            }
            let no_depth = rules
                .likelihood
                .and_then(|l| no_depth_bearing(t, None, l))
                .map(Early::NoDepth);
            (no_depth, widest.map(|(_, m)| m))
        })
        .collect();

    let open: Vec<usize> = (0..tracks.len())
        .filter(|&k| early[k].0.is_none())
        .collect();
    let mut dirs = Vec::new();
    let mut centres = Vec::new();
    let mut offsets = Vec::with_capacity(open.len() + 1);
    for &k in &open {
        offsets.push(dirs.len());
        dirs.extend_from_slice(&tracks[k].dirs);
        centres.extend_from_slice(&tracks[k].centres);
    }
    offsets.push(dirs.len());
    let tris = triangulate_batch(&dirs, &centres, &offsets)
        .expect("every Track holds one centre per direction, offsets ascending over them");

    let solved: Vec<Solved> = open
        .par_iter()
        .zip(tris.par_iter())
        .map(|(&k, tri)| {
            let t = &tracks[k];
            let p = tri.point.coords;
            let front = tri.in_front_of_all_cameras;
            if let Some(at) = t.distance {
                return ranged(t, at, p, front, reproject);
            }
            if rules.cheirality && !front {
                if rules.prune_behind {
                    if let Some(s) = prune_behind(t, p, reproject, rules) {
                        return s;
                    }
                }
                return refused(PointVerdict::Behind, &t.dirs, false);
            }
            if let Some(bar) = rules.bar_px {
                if let Some((lenses, obs)) = reproject {
                    if !clears_bar(lenses, obs, &t.rows, &t.centres, p, bar) {
                        return refused(PointVerdict::OverBar, &t.dirs, front);
                    }
                }
            }
            Solved {
                verdict: PointVerdict::Finite,
                value: [p.x, p.y, p.z, 1.0],
                front,
                pruned: Vec::new(),
                cos_widest: None,
            }
        })
        .collect();

    let mut census = PointCensus {
        seen: n_tracks,
        ..Default::default()
    };
    for (k, t) in tracks.iter().enumerate() {
        census.disagreeing_obs += t.disagreeing.len();
        for &r in &t.disagreeing {
            disagreeing[r] = true;
        }
        match early[k].0 {
            Some(Early::Few) => {
                census.few += 1;
                verdicts[t.slot] = PointVerdict::Few;
                xyzw[t.slot] = match rules.few {
                    FewObservations::Absent => [f64::NAN; 4],
                    FewObservations::Bearing => match t.dirs.first() {
                        Some(d) => unit([d.x, d.y, d.z]),
                        None => unit(FALLBACK_DIRECTION),
                    },
                };
            }
            Some(Early::Marked) => {
                census.marked += 1;
                verdicts[t.slot] = PointVerdict::Marked;
                xyzw[t.slot] = bearing(&t.dirs);
            }
            Some(Early::Thin) => {
                census.thin += 1;
                verdicts[t.slot] = PointVerdict::Thin;
                xyzw[t.slot] = bearing(&t.dirs);
            }
            Some(Early::NoDepth(b)) => {
                census.no_depth += 1;
                verdicts[t.slot] = PointVerdict::NoDepth;
                xyzw[t.slot] = unit([b.x, b.y, b.z]);
            }
            Some(Early::NoConsensus) => {
                // Absent whatever `few` says: `few` is about a track with too
                // few rays to say anything, and this one has rays that say
                // contradictory things, so no estimate stands for them.
                census.no_consensus += 1;
                verdicts[t.slot] = PointVerdict::NoConsensus;
            }
            None => {}
        }
    }
    let mut angles: Vec<f64> = Vec::new();
    for (&k, s) in open.iter().zip(&solved) {
        let slot = tracks[k].slot;
        verdicts[slot] = s.verdict;
        xyzw[slot] = s.value;
        in_front[slot] = s.front;
        match s.verdict {
            PointVerdict::Finite => {
                census.finite += 1;
                if let Some(m) = early[k].1 {
                    angles.push(m.clamp(-1.0, 1.0).acos().to_degrees());
                }
            }
            PointVerdict::FinitePruned => {
                census.finite_pruned += 1;
                census.pruned_obs += s.pruned.len();
                for &r in &s.pruned {
                    pruned[r] = true;
                }
                // The surviving rays are what the estimate rests on, so the
                // angle it reports is theirs.
                if let Some(m) = s.cos_widest.or(early[k].1) {
                    angles.push(m.clamp(-1.0, 1.0).acos().to_degrees());
                }
            }
            PointVerdict::Ranged => census.ranged += 1,
            PointVerdict::Behind => census.behind += 1,
            PointVerdict::OverBar => census.over_bar += 1,
            _ => unreachable!("a solved track carries a solved verdict"),
        }
    }
    census.triangulation_angle_median_deg = if angles.is_empty() {
        None
    } else {
        Some(median_in_place(&mut angles))
    };

    TriangulatedPoints {
        xyzw,
        verdicts,
        in_front,
        pruned,
        disagreeing,
        census,
    }
}

/// How many Gauss-Newton steps the distance rule takes on the sphere, and how
/// many dampings it tries per step.
const DISTANCE_STEPS: usize = 8;
const DISTANCE_DAMPINGS: usize = 6;

/// The squared-pixel cost the distance rule charges an observation the camera
/// model refuses to project, so a step that pushes an observation out of the
/// domain is never cheaper than one that keeps it in.
const DISTANCE_PENALTY: f64 = 1e12;

/// A ranged track: the caller's distance kept, the direction from the caller's
/// origin read from the observations.
///
/// At `distance = ∞` this is the direction case exactly -- the normalized mean
/// of the track's rays, the same bytes the `marks` rule returns -- and no
/// origin is read. At a finite distance the point is `X = O + r·d` and only `d`
/// moves, so the estimate is the direction from `O` that minimizes the sum of
/// squared reprojection residuals at this geometry.
///
/// The minimization starts from the free solve when that lands finite and in
/// front of every observing camera, and from the track's mean ray otherwise:
/// the free point is the best statement the rays alone make about where the
/// track is, and its direction from `O` is within the basin of the constrained
/// optimum whenever the distance and the rays agree at all. The operation holds
/// no incoming direction of its own, so this is the whole start rule.
fn ranged(
    track: &Track,
    at: PointDistance,
    free: Vector3<f64>,
    free_in_front: bool,
    reproject: Option<(Lenses<'_>, ObservationSet<'_>)>,
) -> Solved {
    if !at.distance.is_finite() {
        return Solved {
            verdict: PointVerdict::Ranged,
            value: bearing(&track.dirs),
            front: false,
            pruned: Vec::new(),
            cos_widest: None,
        };
    }
    let origin = Vector3::new(at.origin[0], at.origin[1], at.origin[2]);
    let start = {
        let from_free = free - origin;
        let n = from_free.norm();
        if free_in_front && n > 0.0 && n.is_finite() {
            from_free / n
        } else {
            let b = bearing(&track.dirs);
            Vector3::new(b[0], b[1], b[2])
        }
    };
    let d = match reproject {
        Some((lenses, obs)) => {
            refine_ranged_direction(lenses, obs, &track.rows, origin, at.distance, start)
        }
        // `check_distances` refuses the ray form, so this is unreachable for a
        // ranged track; the start direction is the honest answer if it ever is.
        None => start,
    };
    let x = origin + at.distance * d;
    let front =
        (0..track.dirs.len()).all(|i| (x - track.centres[i].coords).dot(&track.dirs[i]) > 0.0);
    Solved {
        verdict: PointVerdict::Ranged,
        value: [x.x, x.y, x.z, 1.0],
        front,
        pruned: Vec::new(),
        cos_widest: None,
    }
}

/// Gauss-Newton on the sphere for a ranged track's direction.
///
/// The parameter is `d` in its own 2-DOF tangent plane, rebuilt at each step:
/// `d ← normalize(d + B(d)·δ)` with the residual `uv(R·(O + r·d) + t) − uv_obs`
/// and the row block `J_uv · R · r · B(d)`. The step is damped like the
/// adjustment's, and only a step that lowers the summed squared residual is
/// taken, so the rule cannot walk a track away from its pixels however badly
/// the distance and the rays disagree.
fn refine_ranged_direction(
    lenses: Lenses<'_>,
    obs: ObservationSet<'_>,
    rows: &[usize],
    origin: Vector3<f64>,
    distance: f64,
    start: Vector3<f64>,
) -> Vector3<f64> {
    if !(start.x.is_finite() && start.y.is_finite() && start.z.is_finite()) {
        return start;
    }
    let pose = |k: usize| {
        let i = obs.obs_image[k] as usize;
        let t = i * 3;
        (
            pose_rotation(obs, i),
            Vector3::new(
                obs.translations[t],
                obs.translations[t + 1],
                obs.translations[t + 2],
            ),
        )
    };
    let cost = |d: &Vector3<f64>| -> f64 {
        let x = origin + distance * d;
        let mut c = 0.0;
        for &k in rows {
            let (r, t) = pose(k);
            let p = r * x + t;
            let cam = lenses.of(obs.obs_image[k] as usize);
            match cam.ray_to_pixel([p.x, p.y, p.z]) {
                Some((u, v)) => {
                    let [du, dv] = cam.pixel_offset([obs.uv[2 * k], obs.uv[2 * k + 1]], [u, v]);
                    c += du * du + dv * dv;
                }
                None => c += DISTANCE_PENALTY,
            }
        }
        c
    };
    let mut d = start;
    let mut best = cost(&d);
    let mut lambda = 1e-6;
    for _ in 0..DISTANCE_STEPS {
        let (b1, b2) = tangent_basis(&d);
        let x = origin + distance * d;
        let mut h = Matrix2::zeros();
        let mut g = Vector2::zeros();
        for &k in rows {
            let (r, t) = pose(k);
            let p = r * x + t;
            let cam = lenses.of(obs.obs_image[k] as usize);
            let Some((u, v)) = cam.ray_to_pixel([p.x, p.y, p.z]) else {
                continue;
            };
            let Some(jp) = cam.pixel_jacobian([p.x, p.y, p.z]) else {
                continue;
            };
            let rm = r.to_rotation_matrix().into_inner();
            let col = |b: Vector3<f64>| {
                let w = rm * b * distance;
                Vector2::new(
                    jp[0][0] * w.x + jp[0][1] * w.y + jp[0][2] * w.z,
                    jp[1][0] * w.x + jp[1][1] * w.y + jp[1][2] * w.z,
                )
            };
            let j = Matrix2::from_columns(&[col(b1), col(b2)]);
            let res = Vector2::from(cam.pixel_offset([obs.uv[2 * k], obs.uv[2 * k + 1]], [u, v]));
            h += j.transpose() * j;
            g += j.transpose() * res;
        }
        let mut stepped = false;
        for _ in 0..DISTANCE_DAMPINGS {
            let mut hd = h;
            for dd in 0..2 {
                hd[(dd, dd)] += lambda * h[(dd, dd)].max(1e-12);
            }
            let Some(inv) = hd.try_inverse() else {
                lambda *= 4.0;
                continue;
            };
            let delta = -(inv * g);
            let cand = (d + b1 * delta[0] + b2 * delta[1]).normalize();
            let c = cost(&cand);
            if c < best {
                d = cand;
                best = c;
                lambda = (lambda * 0.5).max(1e-12);
                stepped = true;
                break;
            }
            lambda *= 4.0;
        }
        if !stepped {
            break;
        }
    }
    d
}

/// An orthonormal basis `[b1 | b2]` of the tangent plane `d⊥` of a unit
/// direction, rebuilt at each linearization that perturbs one.
///
/// Shared with the adjustment's own 2-DOF point parameterization, so a
/// direction moves through the same basis wherever it is refined.
pub(crate) fn tangent_basis(d: &Vector3<f64>) -> (Vector3<f64>, Vector3<f64>) {
    let anchor = if d.x.abs() < 0.9 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let b1 = d.cross(&anchor).normalize();
    let b2 = d.cross(&b1);
    (b1, b2)
}

/// A track a rule refused: the mean of its own rays, nothing pruned.
fn refused(verdict: PointVerdict, dirs: &[Vector3<f64>], front: bool) -> Solved {
    Solved {
        verdict,
        value: bearing(dirs),
        front,
        pruned: Vec::new(),
        cos_widest: None,
    }
}

/// Read the cheirality failure of `p` per observation and, where the failing
/// observations are a strict minority, solve again without them.
///
/// The failing set is the observations whose depth along their own ray is
/// non-positive, which is the same test the batch solve reports as the track's
/// in-front flag. A minority of them is a track whose observations still name a
/// majority; at a tie there is no majority to solve on, so a tie is not a
/// minority and the track keeps the whole-track verdict. A minority of a track
/// of two is impossible, so a rescue never leaves fewer than two rays.
///
/// The reduced track is then re-read by the rules the full one would have been:
/// the floor over the surviving pair angles, the likelihood rule over the
/// surviving rays, cheirality again over the new solve, and the bar over the
/// surviving observations. `None` where any of them refuses, which leaves the
/// track the bearing it would have been anyway, with nothing pruned.
fn prune_behind(
    track: &Track,
    p: Vector3<f64>,
    reproject: Option<(Lenses<'_>, ObservationSet<'_>)>,
    rules: PointRules<'_>,
) -> Option<Solved> {
    let n = track.dirs.len();
    let behind: Vec<usize> = (0..n)
        .filter(|&i| (p - track.centres[i].coords).dot(&track.dirs[i]) <= 0.0)
        .collect();
    if behind.is_empty() || 2 * behind.len() >= n {
        return None;
    }
    let mut drop = vec![false; n];
    for &i in &behind {
        drop[i] = true;
    }
    let keep: Vec<usize> = (0..n).filter(|&i| !drop[i]).collect();
    let dirs: Vec<Vector3<f64>> = keep.iter().map(|&i| track.dirs[i]).collect();
    let centres: Vec<Point3<f64>> = keep.iter().map(|&i| track.centres[i]).collect();
    let rows: Vec<usize> = keep.iter().map(|&i| track.rows[i]).collect();

    let mut cos_widest = None;
    if let Some(c) = rules.floor_rad.map(f64::cos) {
        let m = smallest_pairwise_cosine(&dirs);
        if m > c {
            return None;
        }
        cos_widest = Some(m);
    }
    if let Some(l) = rules.likelihood {
        if no_depth_bearing(track, Some(&keep), l).is_some() {
            return None;
        }
    }
    let tri = triangulate_batch(&dirs, &centres, &[0, dirs.len()])
        .expect("the kept directions and centres are taken at the same rows");
    let q = tri[0].point.coords;
    if !tri[0].in_front_of_all_cameras {
        return None;
    }
    if let Some(bar) = rules.bar_px {
        if let Some((lenses, obs)) = reproject {
            if !clears_bar(lenses, obs, &rows, &centres, q, bar) {
                return None;
            }
        }
    }
    Some(Solved {
        verdict: PointVerdict::FinitePruned,
        value: [q.x, q.y, q.z, 1.0],
        front: true,
        pruned: behind.iter().map(|&i| track.rows[i]).collect(),
        cos_widest,
    })
}

/// One image's world-to-camera rotation, taken as given.
///
/// The components are NOT renormalized: a caller holding a unit quaternion gets
/// its own rotation back bit for bit, which is what lets an optimizer route its
/// own re-estimation through this operation without moving its poses. The
/// bindings check the norm before handing anything over.
fn pose_rotation(obs: ObservationSet<'_>, image: usize) -> UnitQuaternion<f64> {
    let o = image * 4;
    UnitQuaternion::new_unchecked(Quaternion::new(
        obs.quats_wxyz[o],
        obs.quats_wxyz[o + 1],
        obs.quats_wxyz[o + 2],
        obs.quats_wxyz[o + 3],
    ))
}

/// The normalized mean of a track's rays as an `xyzw` bearing, or the fallback
/// direction where it has no ray.
fn bearing(dirs: &[Vector3<f64>]) -> [f64; 4] {
    if dirs.is_empty() {
        return unit(FALLBACK_DIRECTION);
    }
    let mut s = Vector3::<f64>::zeros();
    for d in dirs {
        s += d;
    }
    let n = dirs.len() as f64;
    unit([s.x / n, s.y / n, s.z / n])
}

/// `v` scaled to unit length, as an `xyzw` with `w = 0`.
fn unit(v: [f64; 3]) -> [f64; 4] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 0.0 && n.is_finite() {
        [v[0] / n, v[1] / n, v[2] / n, 0.0]
    } else {
        [
            FALLBACK_DIRECTION[0],
            FALLBACK_DIRECTION[1],
            FALLBACK_DIRECTION[2],
            0.0,
        ]
    }
}

/// The smallest cosine over every pair of a track's rays, the diagonal
/// included: a pairwise statistic, read from the rays alone.
pub(crate) fn smallest_pairwise_cosine(dirs: &[Vector3<f64>]) -> f64 {
    let mut m = f64::INFINITY;
    for (a, x) in dirs.iter().enumerate() {
        for y in &dirs[a..] {
            let c = x.dot(y);
            if c < m {
                m = c;
            }
        }
    }
    m
}

/// Whether the median finite reprojection residual over `rows` sits inside the
/// bar.
///
/// `rows` are observation indices and `centres` the matching camera centres, so
/// the caller states which of a track's observations vote: the whole track, or
/// the survivors of a cheirality prune. Observations the camera model refuses to
/// project carry no residual and do not vote; a set where none of them projects
/// fails the bar.
fn clears_bar(
    lenses: Lenses<'_>,
    obs: ObservationSet<'_>,
    rows: &[usize],
    centres: &[Point3<f64>],
    p: Vector3<f64>,
    bar: f64,
) -> bool {
    let mut res: Vec<f64> = Vec::with_capacity(rows.len());
    for (n, &k) in rows.iter().enumerate() {
        let i = obs.obs_image[k] as usize;
        let d = p - centres[n].coords;
        let xc = pose_rotation(obs, i) * d;
        let cam = lenses.of(i);
        if let Some((u, v)) = cam.ray_to_pixel([xc.x, xc.y, xc.z]) {
            let [du, dv] = cam.pixel_offset([u, v], [obs.uv[2 * k], obs.uv[2 * k + 1]]);
            let r = (du * du + dv * dv).sqrt();
            if r.is_finite() {
                res.push(r);
            }
        }
    }
    !res.is_empty() && median_in_place(&mut res) <= bar
}

mod consensus;

pub use consensus::{CONSENSUS_EXHAUSTIVE_OBSERVATIONS, CONSENSUS_SAMPLED_PAIRS};

#[cfg(test)]
mod tests;
