// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! One start: its square grown while the photographs kept back agree with the
//! surface measured from the others, and the patch the largest one gives.

use std::sync::Arc;

use nalgebra::{Point3, Vector3};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use sfmtool_sfmr_format::{decode_patch_height, PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED};

use crate::bench::normal::{
    choose_views, masked_plane_normal, MaskedPlaneNormalOptions, NormalError,
};
use crate::bench::steps::track_of_point;
use crate::camera::PhotographReadError;
use crate::geometry::viewing_angle::max_viewing_angle;
use crate::numeric::median;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::reconstruction::data::Point3D;
use crate::reconstruction::edited::{EditedReconstruction, PointRecord, RecordObservation};
use crate::reconstruction::triangulation::triangulate_track;

use super::matching::{offset_of, Match, Matcher, Reach, Surface, Window};
use super::starts::{Candidates, StartFrame, PLANE_TOLERANCE};
use super::texels::{agreeing_share, holds_up, kept_part, share_of, shown_part, widened, TEXELS};
use super::{
    square, PatchCoverOptions, SizeOutcome, SizeTried, StartOutcome, MIN_FACING_COSINE, RESOLUTION,
};

/// The most sizes one start tries, which bounds the loop. The first is at least
/// 36 photograph pixels wide at the default `min_texel_px`, so the eighth, were
/// every one twice the last, is at least 4,608. Few photographs hold half of a
/// square that large, and where fewer than three do growth has ended already.
const MAX_SIZES: usize = 8;
/// The photographs a size needs, the reference among them: two to measure it
/// from and one kept back to judge it.
const MIN_PHOTOGRAPHS: usize = 3;
/// How often a photograph is asked for its keypoint before it is left out: once
/// at the size its track first comes inside the square, and once more at the
/// next size that asks, whose larger square may match where the smaller did
/// not. Each time costs a search. The value was chosen and not fitted to a
/// measurement.
const MAX_ASKED: usize = 2;
/// How far a photograph's keypoint is sought before any size has passed, when
/// the square's depth and tilt are those of the start's group of points.
const FIRST_REACH: Reach = Reach {
    texels: 2.0,
    share: 0.1,
};
/// And once a size has passed, or the centre is triangulated.
const REACH: Reach = Reach {
    texels: 2.0,
    share: 0.04,
};
/// The largest angle between the placed keypoints' rays past which the centre
/// is triangulated from them, in degrees.
const MIN_TRIANGULATION_ANGLE_DEG: f64 = 4.0;
/// The share of the texels judged at the first size that must agree.
const MIN_FIRST_SHARE: f64 = 0.3;
/// The share of a judging photograph's texels that must agree at the first
/// size for it to judge the larger ones: one that does not show the start says
/// nothing about them.
const MIN_JUDGE_SHARE: f64 = 0.5;
/// The share of the kept texels it judges that must agree in a photograph for
/// it to observe the patch.
const MIN_OBSERVED_SHARE: f64 = 0.5;
/// The share of the kept texels a photograph must show to observe the patch.
const MIN_SHOWN_SHARE: f64 = 0.3;
/// How far in front of the patch's plane a point must be to hide it, in the
/// patch's half-extents. The patch's own surface rises from the plane, and the
/// input's points scatter about it, so a point near the plane is as likely on
/// the patch as in front of it. Where the line is drawn was chosen and not
/// fitted to a measurement.
const HIDING_DISTANCE: f64 = 0.3;
/// A texel's side, in the patch's half-extents.
const TEXEL: f64 = 2.0 / RESOLUTION as f64;
/// How far from a square a point may lie for its photographs to be asked about
/// it, in the square's texels, where [`PLANE_TOLERANCE`] of the start's own
/// half-extent is less. The square's surface is not measured yet, so its plane
/// may be off by more than one texel. The value was chosen and not fitted to a
/// measurement.
const NEAR_SQUARE_TEXELS: f64 = 2.0;
/// How far from a measured surface a point may lie and count as on it, in the
/// surface's texels, where [`PLANE_TOLERANCE`] of the point's own half-extent
/// is less: the surface has one height a texel, so it says nothing finer.
const NEAR_SURFACE_TEXELS: f64 = 1.0;
/// The seed of the choice of the photographs kept back.
const JUDGES_SEED: u64 = 5;
/// An observation is set aside while the centre is triangulated where its ray
/// passes the centre this many times farther than the median ray, as an angle
/// at the camera. Where keypoints are off by normally distributed errors of one
/// size in `x` and `y`, one in 2⁹ = 512 misses by three medians, so what is set
/// aside is nearly always a wrong match.
const MAX_RAY_MISS: f64 = 3.0;

/// What every start reads.
pub(super) struct Grower<'a> {
    pub(super) candidates: &'a Candidates,
    /// An empty copy of the input at the patches' resolution, which the
    /// masked-plane step reads each start's one point from.
    pub(super) base: &'a Arc<crate::SfmrReconstruction>,
    pub(super) images: &'a [ProjectedImage<'a>],
    pub(super) matcher: Matcher<'a>,
    pub(super) options: &'a PatchCoverOptions,
    pub(super) masked_plane: MaskedPlaneNormalOptions,
}

/// A photograph's keypoint of a patch.
type Keypoint = (u32, [f64; 2]);

/// One photograph's observation of a cover patch.
pub(super) struct Shown {
    pub(super) image: u32,
    pub(super) keypoint: [f64; 2],
    /// The texels it shows.
    pub(super) texels: Vec<bool>,
}

/// A patch ready to be judged on what it covers.
pub(super) struct Grown {
    pub(super) surface: Surface,
    /// The reference image, one of `observations`.
    pub(super) reference: u32,
    /// The texels kept.
    pub(super) kept: Vec<bool>,
    /// By image.
    pub(super) observations: Vec<Shown>,
}

/// What came of one start, before it is known what it covers.
pub(super) struct Tried {
    pub(super) sizes: Vec<SizeTried>,
    /// The half-extent of the largest size that passed.
    pub(super) passed_half: Option<f64>,
    /// The kept share of the largest size that passed.
    pub(super) kept_share: Option<f64>,
    pub(super) result: Result<Grown, StartOutcome>,
}

/// The largest size that passed so far.
struct Passed {
    surface: Surface,
    /// Each judging photograph's score per texel.
    judged: Vec<(u32, Vec<f32>)>,
}

/// What one start knows as its sizes grow: where its centre is, and the
/// keypoints of the photographs placed so far.
struct Growth {
    start: StartFrame,
    centre: Vector3<f64>,
    keypoints: Vec<Keypoint>,
    /// The images asked for a keypoint, each once per time.
    asked: Vec<u32>,
}

impl Growth {
    fn keypoint(&self, image: u32) -> Option<[f64; 2]> {
        self.keypoints
            .iter()
            .find(|(i, _)| *i == image)
            .map(|&(_, xy)| xy)
    }

    fn placed(&self) -> Vec<u32> {
        let mut images: Vec<u32> = self.keypoints.iter().map(|&(i, _)| i).collect();
        images.sort_unstable();
        images
    }
}

impl Grower<'_> {
    /// Grow candidate `k`'s patch and read what each photograph shows of it.
    pub(super) fn try_start(&self, k: usize) -> Result<Tried, PhotographReadError> {
        let mut sizes = Vec::new();
        let failed = |sizes, outcome| Tried {
            sizes,
            passed_half: None,
            kept_share: None,
            result: Err(outcome),
        };
        let Some(start) = self.candidates.start_frame(k, self.matcher.photos) else {
            return Ok(failed(sizes, StartOutcome::NothingMeasured));
        };
        let mut growth = Growth {
            centre: start.patch.center.coords,
            keypoints: vec![(start.reference, start.keypoint)],
            asked: Vec::new(),
            start,
        };
        let Some(passed) = self.grow(k, &mut growth, &mut sizes)? else {
            return Ok(failed(sizes, StartOutcome::NothingMeasured));
        };
        let judged: Vec<&[f32]> = passed.judged.iter().map(|(_, z)| z.as_slice()).collect();
        let surface = passed.surface;
        let mut kept = kept_part(&judged, &surface.included, self.options.min_zncc as f32);
        // The format wants the centre on the surface: where no photograph kept
        // back agrees on any of the four texels about it, those the step
        // measured stay.
        let middle = RESOLUTION / 2;
        let centre = [(middle - 1) * RESOLUTION, middle * RESOLUTION]
            .map(|row| [row + middle - 1, row + middle]);
        let centre = centre.as_flattened();
        if !centre.iter().any(|&t| kept[t]) {
            for &t in centre {
                kept[t] = surface.included[t];
            }
        }
        let kept_share = share_of(&kept);
        let passed_half = surface.half();
        let result = if kept_share < self.options.min_kept_share {
            Err(StartOutcome::LittleKept)
        } else {
            let observations = self.observations(k, &growth, &surface, &kept)?;
            if observations.len() < self.options.min_observations {
                Err(StartOutcome::FewObservations {
                    observations: observations.len(),
                })
            } else {
                let mut grown = Grown {
                    surface,
                    reference: growth.start.reference,
                    kept,
                    observations,
                };
                if self.options.recentre {
                    self.recentre(&mut grown);
                }
                Ok(grown)
            }
        };
        Ok(Tried {
            sizes,
            passed_half: Some(passed_half),
            kept_share: Some(kept_share),
            result,
        })
    }

    /// Measure the start's square at one size after another, doubling while
    /// each passes, and once half a doubling past the last that did.
    fn grow(
        &self,
        k: usize,
        growth: &mut Growth,
        sizes: &mut Vec<SizeTried>,
    ) -> Result<Option<Passed>, PhotographReadError> {
        let candidate = &self.candidates.all[k];
        let reference = growth.start.reference;
        // The first size is the start's own, doubled until a texel of it is
        // `min_texel_px` wide.
        let least = self.options.least_half(candidate);
        let doublings = (least / candidate.half).log2().ceil().max(0.0) as i32;
        let mut half = candidate.half * 2f64.powi(doublings);
        let mut best: Option<Passed> = None;
        let mut judges: Option<Vec<u32>> = None;
        let mut halved = false;
        for round in 0..MAX_SIZES {
            // The square the photographs are asked about: the last one that
            // passed, or the start's.
            let axes = best
                .as_ref()
                .map_or(&growth.start.patch, |b| &b.surface.patch);
            let patch = square(growth.centre, axes.u_axis, axes.normal(), half);
            let tolerance =
                (PLANE_TOLERANCE * candidate.half).max(NEAR_SQUARE_TEXELS * TEXEL * half);
            let wanted: Vec<u32> = self
                .images_about(k, &patch, tolerance)
                .into_iter()
                .filter(|&i| {
                    growth.keypoint(i).is_none()
                        && growth.asked.iter().filter(|&&j| j == i).count() < MAX_ASKED
                })
                .collect();
            let wanted = self.facing(&patch, &wanted);
            growth.asked.extend(&wanted);
            if let Some(best) = &best {
                self.place(growth, &best.surface, &wanted, REACH)?;
            } else {
                let flat = Surface::flat(patch.clone());
                self.place(growth, &flat, &wanted, FIRST_REACH)?;
                if round == 0 && growth.keypoints.len() >= 3 {
                    self.centre_on_ray(growth, candidate.half);
                    let rest: Vec<u32> = wanted
                        .iter()
                        .copied()
                        .filter(|&i| growth.keypoint(i).is_none())
                        .collect();
                    let flat =
                        Surface::flat(square(growth.centre, patch.u_axis, patch.normal(), half));
                    self.place(growth, &flat, &rest, REACH)?;
                }
            }
            let patch = square(growth.centre, patch.u_axis, patch.normal(), half);
            let mut views = self.facing(&patch, &growth.placed());
            if best.is_none() && !views.contains(&reference) {
                views.push(reference);
                views.sort_unstable();
            }
            let side_px =
                2.0 * half * self.matcher.photos[reference as usize].scale(&growth.centre);
            let tried = |outcome| SizeTried {
                half_extent: half,
                side_px,
                outcome,
            };
            if views.len() < MIN_PHOTOGRAPHS {
                sizes.push(tried(SizeOutcome::FewPhotographs));
                if best.is_none() && round == 0 {
                    half *= 2.0;
                    continue;
                }
                break;
            }
            let kept_back = judges.get_or_insert_with(|| {
                let mut others: Vec<u32> =
                    views.iter().copied().filter(|&i| i != reference).collect();
                let seed = (JUDGES_SEED << 32) | u64::from(candidate.point);
                others.shuffle(&mut StdRng::seed_from_u64(seed));
                others.truncate(judge_count(views.len()));
                others
            });
            let judging: Vec<u32> = kept_back
                .iter()
                .copied()
                .filter(|i| views.contains(i))
                .collect();
            let measuring: Vec<u32> = views
                .iter()
                .copied()
                .filter(|i| !kept_back.contains(i))
                .collect();
            if !views.contains(&reference) || judging.is_empty() || measuring.len() < 2 {
                sizes.push(tried(SizeOutcome::FewPhotographs));
                break;
            }
            let measuring = self.spread(&growth.centre, measuring, reference);
            let measured = self.measure(growth, patch, &measuring)?;
            let mut judged = Vec::new();
            if let Some(surface) = &measured {
                judged = self.judge(growth, surface, &judging)?;
                if self.passes(best.as_ref(), surface, &judged) {
                    sizes.push(tried(SizeOutcome::Passed));
                    if best.is_none() && judged.len() > 1 {
                        let bar = self.options.min_zncc as f32;
                        let shows =
                            |z: &[f32]| agreeing_share(z.iter().copied(), bar) >= MIN_JUDGE_SHARE;
                        judged.retain(|(_, z)| shows(z));
                        let still: Vec<u32> = judged.iter().map(|&(i, _)| i).collect();
                        if !still.is_empty() {
                            judges = Some(still);
                        }
                    }
                    best = measured.map(|surface| Passed { surface, judged });
                    if halved {
                        break;
                    }
                    half *= 2.0;
                    continue;
                }
            }
            sizes.push(tried(if measured.is_none() {
                SizeOutcome::NothingMeasured
            } else {
                SizeOutcome::PhotographsDisagree
            }));
            drop(judged);
            match &best {
                None if round == 0 => half *= 2.0,
                Some(best) if !halved => {
                    halved = true;
                    half = best.surface.half() * 2f64.sqrt();
                }
                _ => break,
            }
        }
        Ok(best)
    }

    /// The images observing candidate `k` or a point inside `patch`'s square
    /// and within `tolerance` of its plane.
    fn images_about(&self, k: usize, patch: &OrientedPatch, tolerance: f64) -> Vec<u32> {
        let half = patch.half_extent[0];
        let centre = patch.center.coords;
        let normal = patch.normal();
        // The square's corners are 1.42 half-extents out.
        let mut inside: Vec<usize> = self
            .candidates
            .within(&centre, 1.5 * half)
            .into_iter()
            .filter(|&j| {
                let d = self.candidates.all[j].position - centre;
                d.dot(&patch.u_axis).abs() < half
                    && d.dot(&patch.v_axis).abs() < half
                    && d.dot(&normal).abs() < tolerance
            })
            .collect();
        inside.push(k);
        self.candidates.images(&inside)
    }

    /// Of `images`, the ones whose photograph faces `patch` and holds its
    /// centre and half of it.
    fn facing(&self, patch: &OrientedPatch, images: &[u32]) -> Vec<u32> {
        let (centre, normal) = (patch.center.coords, patch.normal());
        let steps = [-1.0, -0.5, 0.0, 0.5, 1.0];
        images
            .iter()
            .copied()
            .filter(|&image| {
                let photo = &self.matcher.photos[image as usize];
                let holds = |s: f64, t: f64| {
                    photo
                        .camera
                        .project(&patch.to_world(s, t).coords)
                        .is_some_and(|pixel| photo.holds(pixel))
                };
                photo.facing(&centre, &normal) > MIN_FACING_COSINE
                    && holds(0.0, 0.0)
                    && 2 * steps
                        .iter()
                        .flat_map(|&s| steps.iter().map(move |&t| (s, t)))
                        .filter(|&(s, t)| holds(s, t))
                        .count()
                        >= steps.len() * steps.len()
            })
            .collect()
    }

    /// Give each of `images` its keypoint by matching it against the
    /// reference through `surface`, where the two agree.
    fn place(
        &self,
        growth: &mut Growth,
        surface: &Surface,
        images: &[u32],
        reach: Reach,
    ) -> Result<(), PhotographReadError> {
        if images.is_empty() {
            return Ok(());
        }
        let (reference, keypoint) = (growth.start.reference, growth.start.keypoint);
        let Some(template) = self.matcher.template(surface, reference, keypoint, &[])? else {
            return Ok(());
        };
        for &image in images {
            let photo = &self.matcher.photos[image as usize];
            let Some(expected) = photo.camera.project(&surface.centre()) else {
                continue;
            };
            if let Some(found) = self.matcher.find(&template, image, expected, reach)? {
                if f64::from(found.zncc) >= self.options.min_zncc && photo.holds(found.keypoint) {
                    growth.keypoints.push((image, found.keypoint));
                }
            }
        }
        Ok(())
    }

    /// Move the centre along the reference's ray to where the placed
    /// keypoints' rays put it, where they are far enough apart to say and put
    /// it within `limit`.
    fn centre_on_ray(&self, growth: &mut Growth, limit: f64) {
        let Some(met) = self.triangulated(&growth.keypoints) else {
            return;
        };
        let eye = self.matcher.photos[growth.start.reference as usize]
            .camera
            .center;
        let centre = eye + growth.start.ray * (met - eye).dot(&growth.start.ray);
        if (centre - growth.centre).norm() < limit {
            growth.centre = centre;
        }
    }

    /// Where the rays of `keypoints` meet, the ones that pass it much farther
    /// than the others set aside. `None` where they are within
    /// [`MIN_TRIANGULATION_ANGLE_DEG`] of one another.
    fn triangulated(&self, keypoints: &[Keypoint]) -> Option<Vector3<f64>> {
        let (mut eyes, mut rays) = (Vec::new(), Vec::new());
        for &(image, pixel) in keypoints {
            let camera = &self.matcher.photos[image as usize].camera;
            if let Some(ray) = camera.ray(pixel).and_then(|ray| ray.try_normalize(0.0)) {
                eyes.push(Point3::from(camera.center));
                rays.push(ray);
            }
        }
        let meet = |used: &[usize]| {
            let rays: Vec<Vector3<f64>> = used.iter().map(|&i| rays[i]).collect();
            let eyes: Vec<Point3<f64>> = used.iter().map(|&i| eyes[i]).collect();
            let named: Vec<(usize, Vector3<f64>)> = rays.iter().copied().enumerate().collect();
            if max_viewing_angle(&named).to_degrees() <= MIN_TRIANGULATION_ANGLE_DEG {
                return None;
            }
            Some(triangulate_track(&rays, &eyes).ok()??.point.coords)
        };
        let mut used: Vec<usize> = (0..rays.len()).collect();
        let mut met = meet(&used)?;
        // Each round drops or takes back observations; a few rounds settle it.
        for _ in 0..4 {
            let misses: Vec<f64> = rays
                .iter()
                .zip(&eyes)
                .map(|(ray, eye)| {
                    let to = met - eye.coords;
                    to.cross(ray).norm() / to.norm()
                })
                .collect();
            let limit = MAX_RAY_MISS * median(&misses);
            let next: Vec<usize> = (0..rays.len()).filter(|&i| misses[i] <= limit).collect();
            if next == used || next.len() < 2 {
                break;
            }
            used = next;
            met = meet(&used)?;
        }
        Some(met)
    }

    /// At most [`PatchCoverOptions::max_measuring_views`] of `images`, spread
    /// in angle: `reference`, which is one of them, and then each time the one
    /// farthest in angle from those taken ([`choose_views`]). By image.
    fn spread(&self, centre: &Vector3<f64>, images: Vec<u32>, reference: u32) -> Vec<u32> {
        let most = self.options.max_measuring_views;
        let first = images.iter().position(|&i| i == reference);
        let Some(first) = first.filter(|_| images.len() > most) else {
            return images;
        };
        let directions: Vec<Option<Vector3<f64>>> = images
            .iter()
            .map(|&i| {
                let eye = self.matcher.photos[i as usize].camera.center;
                (eye - centre).try_normalize(0.0)
            })
            .collect();
        let mut taken: Vec<u32> = choose_views(&directions, first, most)
            .into_iter()
            .map(|k| images[k])
            .collect();
        taken.sort_unstable();
        taken
    }

    /// The surface the masked-plane normal step measures in `patch`'s square
    /// from `images`, `None` where it measures none or refuses the track.
    fn measure(
        &self,
        growth: &Growth,
        patch: OrientedPatch,
        images: &[u32],
    ) -> Result<Option<Surface>, PhotographReadError> {
        let observations = images
            .iter()
            .filter_map(|&image| Some(observation(image, growth.keypoint(image)?, None)))
            .collect();
        let mut edited = EditedReconstruction::new(self.base.clone());
        let record = PointRecord {
            reference_observation: Some(sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION),
            normal_confidence: self.normal_confidence(),
            ..record_of(&patch, observations)
        };
        let Ok(point) = edited.add_point(record) else {
            return Ok(None);
        };
        let Ok(track) = track_of_point(&edited, point, None) else {
            return Ok(None);
        };
        let (track, _) = match masked_plane_normal(
            &track,
            &edited,
            self.images,
            self.matcher.pool,
            &self.masked_plane,
            self.matcher.progress,
        ) {
            Ok(answer) => answer,
            Err(NormalError::Cancelled) => return Err(PhotographReadError::Cancelled),
            Err(NormalError::Photograph(e)) => return Err(e),
            // A start too few photographs of which can be read is measured no
            // surface, and the next start is tried.
            Err(_) => return Ok(None),
        };
        let Some(payload) = track.track() else {
            return Ok(None);
        };
        let (Some(frame), Some(rows)) = (&payload.patch_frame, payload.patch_surface_in_frame())
        else {
            return Ok(None);
        };
        if rows.status != PatchSurfaceStatus::Measured || rows.height_codes_y_x.len() != TEXELS {
            return Ok(None);
        }
        let included: Vec<bool> = rows
            .height_codes_y_x
            .iter()
            .map(|&code| code != PATCH_HEIGHT_EXCLUDED)
            .collect();
        if !included.contains(&true) {
            return Ok(None);
        }
        Ok(Some(Surface {
            patch: square(
                growth.centre,
                frame.u_axis,
                frame.normal(),
                patch.half_extent[0],
            ),
            heights: rows
                .height_codes_y_x
                .iter()
                .map(|&code| decode_patch_height(code).map_or(0.0, f64::from))
                .collect(),
            included,
        }))
    }

    /// The texel scores of `images`, each matched against the reference
    /// through `surface`.
    fn judge(
        &self,
        growth: &Growth,
        surface: &Surface,
        images: &[u32],
    ) -> Result<Vec<(u32, Vec<f32>)>, PhotographReadError> {
        let (reference, keypoint) = (growth.start.reference, growth.start.keypoint);
        let windows = [Window::Pixels];
        let Some(template) = self
            .matcher
            .template(surface, reference, keypoint, &windows)?
        else {
            return Ok(Vec::new());
        };
        let mut judged = Vec::with_capacity(images.len());
        for &image in images {
            let Some(expected) = growth.keypoint(image) else {
                continue;
            };
            if let Some(mut found) = self.matcher.find(&template, image, expected, REACH)? {
                judged.push((image, found.texels.remove(0)));
            }
        }
        Ok(judged)
    }

    /// Whether the size `surface` was measured at passes: enough of its
    /// texels agree at the first, and it holds up against the last that
    /// passed after that.
    fn passes(&self, best: Option<&Passed>, surface: &Surface, judged: &[(u32, Vec<f32>)]) -> bool {
        let bar = self.options.min_zncc as f32;
        let Some(best) = best else {
            let scores = judged.iter().flat_map(|(_, z)| z.iter().copied());
            return agreeing_share(scores, bar) >= MIN_FIRST_SHARE;
        };
        let pairs: Vec<(&[f32], &[f32])> = best
            .judged
            .iter()
            .filter_map(|(image, small)| {
                let (_, large) = judged.iter().find(|(i, _)| i == image)?;
                Some((small.as_slice(), large.as_slice()))
            })
            .collect();
        !pairs.is_empty() && holds_up(&pairs, surface.half() / best.surface.half(), bar)
    }

    /// The observations of the patch of `surface` whose kept texels are
    /// `kept`: the reference, which shows all of them, and each photograph
    /// that shows the patch's keypoint or a point on its surface and agrees
    /// with the reference on enough of them. By image.
    fn observations(
        &self,
        k: usize,
        growth: &Growth,
        surface: &Surface,
        kept: &[bool],
    ) -> Result<Vec<Shown>, PhotographReadError> {
        let (reference, keypoint) = (growth.start.reference, growth.start.keypoint);
        let (half, centre, normal) = (surface.half(), surface.centre(), surface.patch.normal());
        let on: Vec<usize> = self
            .candidates
            .within(&centre, 1.5 * half)
            .into_iter()
            .filter(|&j| {
                let other = &self.candidates.all[j];
                let d = (other.position - centre) / half;
                let (s, t) = (d.dot(&surface.patch.u_axis), d.dot(&surface.patch.v_axis));
                texel_at(s, t).is_some_and(|texel| kept[texel])
                    && (d.dot(&normal) - surface.height_at(s, t)).abs() * half
                        <= (PLANE_TOLERANCE * other.half).max(NEAR_SURFACE_TEXELS * TEXEL * half)
            })
            .collect();
        let mut images = if on.is_empty() {
            self.candidates.images(&[k])
        } else {
            self.candidates.images(&on)
        };
        images = self.facing(&surface.patch, &images);
        images.extend(growth.placed());
        images.sort_unstable();
        images.dedup();

        let mut shown = vec![Shown {
            image: reference,
            keypoint,
            texels: kept.to_vec(),
        }];
        let windows = [Window::Share];
        let Some(template) = self
            .matcher
            .template(surface, reference, keypoint, &windows)?
        else {
            return Ok(shown);
        };
        let bar = self.options.min_zncc as f32;
        let kept_count = kept.iter().filter(|k| **k).count();
        for image in images.into_iter().filter(|&i| i != reference) {
            let photo = &self.matcher.photos[image as usize];
            let Some(expected) = growth
                .keypoint(image)
                .or_else(|| photo.camera.project(&centre))
            else {
                continue;
            };
            let Some(Match {
                keypoint, texels, ..
            }) = self.matcher.find(&template, image, expected, REACH)?
            else {
                continue;
            };
            let scores = &texels[0];
            let (mut judged, mut agree) = (0usize, 0usize);
            for t in (0..TEXELS).filter(|&t| kept[t] && !scores[t].is_nan()) {
                judged += 1;
                agree += usize::from(scores[t] > bar);
            }
            if judged == 0 || (agree as f64) < MIN_OBSERVED_SHARE * judged as f64 {
                continue;
            }
            let texels = shown_part(kept, scores, &self.hidden(surface, image), bar);
            let count = texels.iter().filter(|t| **t).count();
            if (count as f64) < MIN_SHOWN_SHARE * kept_count as f64 || !photo.holds(keypoint) {
                continue;
            }
            shown.push(Shown {
                image,
                keypoint,
                texels,
            });
        }
        shown.sort_by_key(|s| s.image);
        Ok(shown)
    }

    /// The texels of `surface` that a point of the input the photograph shows
    /// lies in front of, and those beside them.
    fn hidden(&self, surface: &Surface, image: u32) -> Vec<bool> {
        let eye = self.matcher.photos[image as usize].camera.center;
        let (half, centre, normal) = (surface.half(), surface.centre(), surface.patch.normal());
        let eye_height = (eye - centre).dot(&normal);
        let mut hidden = vec![false; TEXELS];
        for point in &self.candidates.seen[image as usize] {
            let height = (point - centre).dot(&normal);
            // In front: on the camera's side of the plane, well off it, and
            // nearer to it than the camera is.
            if height * eye_height.signum() <= HIDING_DISTANCE * half
                || height.abs() >= eye_height.abs()
            {
                continue;
            }
            let on_plane = eye + (point - eye) * (eye_height / (eye_height - height));
            let d = (on_plane - centre) / half;
            if let Some(texel) =
                texel_at(d.dot(&surface.patch.u_axis), d.dot(&surface.patch.v_axis))
            {
                hidden[texel] = true;
            }
        }
        widened(&hidden)
    }

    /// Move the patch to where its own keypoints triangulate, where they say
    /// and it is within the patch's half-extent. The surface goes with it,
    /// and each photograph still shows the centre at its keypoint.
    fn recentre(&self, grown: &mut Grown) {
        let keypoints: Vec<Keypoint> = grown
            .observations
            .iter()
            .map(|o| (o.image, o.keypoint))
            .collect();
        if let Some(met) = self.triangulated(&keypoints) {
            if (met - grown.surface.centre()).norm() < grown.surface.half() {
                grown.surface.patch.center = Point3::from(met);
            }
        }
    }

    /// The record of the point `grown` is written as.
    pub(super) fn record(&self, grown: &Grown) -> PointRecord {
        let surface = &grown.surface;
        let mut squares = 0.0;
        let mut observations = Vec::with_capacity(grown.observations.len());
        for shown in &grown.observations {
            let photo = &self.matcher.photos[shown.image as usize];
            if let Some([dx, dy]) = offset_of(surface, photo, shown.keypoint) {
                squares += dx * dx + dy * dy;
            }
            observations.push(observation(
                shown.image,
                shown.keypoint,
                Some(sfmtool_sfmr_format::pack_visibility_bits(&shown.texels)),
            ));
        }
        let reference = grown
            .observations
            .iter()
            .position(|o| o.image == grown.reference);
        let codes: Vec<i8> = surface
            .heights
            .iter()
            .zip(&grown.kept)
            .map(|(&h, &kept)| {
                if kept {
                    // The heights were decoded from codes, so each has one.
                    sfmtool_sfmr_format::encode_patch_height(h).unwrap_or(0)
                } else {
                    PATCH_HEIGHT_EXCLUDED
                }
            })
            .collect();
        let count = observations.len().max(1) as f64;
        let mut record = record_of(&surface.patch, observations);
        record.point.rms_reprojection_error = (squares / count).sqrt() as f32;
        record.reference_observation = reference.map(|r| r as i32);
        record.patch_height_codes_y_x =
            ndarray::Array2::from_shape_vec((RESOLUTION, RESOLUTION), codes).ok();
        record.patch_surface_status = Some(PatchSurfaceStatus::Measured);
        record.normal_confidence = self.normal_confidence();
        record
    }

    /// A normal measured from the photographs, where the input says how far
    /// its normals are.
    fn normal_confidence(&self) -> Option<u8> {
        let held = self.base.point_set.normal_confidence.is_some();
        held.then_some(u8::MAX)
    }
}

/// The texel at `(s, t)` of a square, `None` off it.
fn texel_at(s: f64, t: f64) -> Option<usize> {
    if !(s.abs() < 1.0 && t.abs() < 1.0) {
        return None;
    }
    let index = |v: f64| ((v * 0.5 * RESOLUTION as f64) as usize).min(RESOLUTION - 1);
    Some(index(1.0 - t) * RESOLUTION + index(s + 1.0))
}

/// How many of `views` photographs are kept back to judge: a third, two to
/// four of them, and the one that is left of three.
fn judge_count(views: usize) -> usize {
    match views {
        0..=2 => 0,
        3 => 1,
        n => (n / 3).clamp(2, 4),
    }
}

/// An observation at `keypoint` of `image` with `bits`.
fn observation(image: u32, keypoint: [f64; 2], bits: Option<Vec<u8>>) -> RecordObservation {
    RecordObservation {
        image_index: image,
        feature_index: None,
        keypoint_xy: Some(keypoint.map(|v| v as f32)),
        confidence: None,
        reading: None,
        patch_visibility_y_x_bits: bits,
    }
}

/// The record of a point at `patch` seen by `observations`, stating nothing
/// else.
fn record_of(patch: &OrientedPatch, observations: Vec<RecordObservation>) -> PointRecord {
    let [u, v] = patch.stored_halfvecs();
    PointRecord {
        point: Point3D {
            position: patch.center,
            w: 1.0,
            color: [0; 3],
            rms_reprojection_error: 0.0,
            normal: patch.normal().cast(),
        },
        observations,
        patch_u_halfvec: Some(u),
        patch_v_halfvec: Some(v),
        patch_bitmap: None,
        patch_height_codes_y_x: None,
        patch_surface_status: None,
        normal_confidence: None,
        constraint: None,
        reference_observation: None,
        display_only_reference: false,
        reading_options: None,
    }
}
