// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Candidate track spawning: localize a new track at an in-plane offset from an
//! existing patched point.
//!
//! A **candidate** is a synthetic patch placed at `X_p + du·hu_p + dv·hv_p` —
//! the parent's frame translated along its own half-extent vectors, so a request
//! speaks the patch's own scale and stays in its plane. The candidate is then put
//! through exactly the machinery a real track is localized with: discrete
//! cross-view [localization](super::keypoint_localize), [sub-pixel
//! refinement](super::keypoint_subpixel), triangulation of the refined keypoints'
//! rays, and the same acceptance gates. What comes back is a vetted
//! `(position, views, keypoints)` per request.
//!
//! Callers pick the offsets and assemble the survivors; the primitive does
//! neither. No pipeline calls it: the binding and the tests are its only users.
//!
//! A candidate that fails a gate is reported with the stage that killed it
//! rather than dropped, so a caller can budget and diagnose on the counts.
//!
//! See `specs/core/patch/candidate-track-spawning.md`.

use nalgebra::{Point3, Vector3};

use super::cloud::{OrientedPatch, PatchCloud};
use super::keypoint_localize::{
    localize_patch_cloud_keypoints, project_unclipped, KeypointLocalizeParams, LocalizeError,
};
use super::keypoint_subpixel::{refine_patch_cloud_keypoints, KeypointSubpixelParams};
use super::normal_refine::ProjectedImage;
use crate::camera::sampler::RegionPool;
use crate::camera::PhotographReadError;
use crate::progress::Progress;
use crate::reconstruction::triangulation::triangulate_batch;

/// Tunables for [`spawn_candidate_tracks`]. The defaults are the spec's.
#[derive(Debug, Clone, PartialEq)]
pub struct SpawnParams {
    /// The `R×R` sampling grid every stage scores on, as in localization.
    pub resolution: u32,
    /// Localizer search half-width, in patch-grid px
    /// ([`KeypointLocalizeParams::search`]).
    pub search: f64,
    /// Localizer shift gate, in source-image px
    /// ([`KeypointLocalizeParams::max_shift_px`]). Wider than the localizer's own
    /// default: a candidate is a hypothesis, and the offset that produced it is
    /// exactly the displacement the search has to be free to walk back.
    pub max_shift_px: f64,
    /// Run the sub-pixel refinement ([`refine_patch_cloud_keypoints`]) on the
    /// localized keypoints, against the reference the localizer aligned them
    /// to. `false` skips it, so the discrete keypoints go straight to
    /// triangulation.
    pub refine_subpixel: bool,
    /// Surviving-view floor: a candidate with fewer surviving views is
    /// [`SpawnStatus::TooFewViews`].
    pub min_views: u32,
    /// Acceptance gate on the RMS reprojection error of the triangulated
    /// position against the refined keypoints, in source-image px.
    pub max_reproj_rms_px: f64,
}

impl Default for SpawnParams {
    fn default() -> Self {
        Self {
            resolution: 24,
            search: 6.0,
            max_shift_px: 8.0,
            refine_subpixel: true,
            min_views: 3,
            max_reproj_rms_px: 2.0,
        }
    }
}

/// Why a candidate is or is not a track. The discriminants are the wire values
/// the binding reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SpawnStatus {
    /// Passed every gate: the triangulated position and its observations stand.
    Spawned = 0,
    /// Fewer than [`SpawnParams::min_views`] views survived localization.
    TooFewViews = 1,
    /// Non-finite triangulation, a degenerate (unobservable-depth) solve, or a
    /// point that is not in front of every surviving camera.
    BadTriangulation = 2,
    /// The RMS reprojection error against the refined keypoints exceeds
    /// [`SpawnParams::max_reproj_rms_px`].
    HighReproj = 3,
}

/// The result of one [`spawn_candidate_tracks`] batch: per-candidate arrays plus
/// the surviving observations in CSR layout.
#[derive(Debug, Clone, Default)]
pub struct SpawnedTracks {
    /// Per candidate, the [`SpawnStatus`] discriminant.
    pub status: Vec<u8>,
    /// Per candidate, the triangulated position. `NaN` for a candidate that is
    /// not [`SpawnStatus::Spawned`].
    pub positions: Vec<[f64; 3]>,
    /// Per candidate, the requested centre `X_c` — always filled, so a caller can
    /// measure how far the localized position moved from what it asked for.
    pub requested_centers: Vec<[f64; 3]>,
    /// Per candidate, the RMS reprojection error of [`positions`](Self::positions)
    /// against the refined keypoints. `NaN` for a candidate that died before the
    /// reprojection stage.
    pub reproj_rms_px: Vec<f64>,
    /// Per candidate, how many views survived to triangulation (`0` when none
    /// did).
    pub n_views: Vec<u32>,
    /// CSR row boundaries over the observation arrays, `n + 1` entries. A
    /// candidate that never reached triangulation owns an empty range.
    pub obs_offsets: Vec<u32>,
    /// Per surviving observation, the image index, ascending within a candidate.
    pub obs_view_indexes: Vec<u32>,
    /// Per surviving observation, the refined keypoint in source-image px,
    /// parallel to [`obs_view_indexes`](Self::obs_view_indexes).
    pub obs_keypoints_xy: Vec<[f64; 2]>,
}

impl SpawnedTracks {
    /// An all-empty result with `n + 1` CSR offsets, ready to be filled.
    fn with_capacity(n: usize) -> Self {
        Self {
            status: Vec::with_capacity(n),
            positions: Vec::with_capacity(n),
            requested_centers: Vec::with_capacity(n),
            reproj_rms_px: Vec::with_capacity(n),
            n_views: Vec::with_capacity(n),
            obs_offsets: Vec::with_capacity(n + 1),
            obs_view_indexes: Vec::new(),
            obs_keypoints_xy: Vec::new(),
        }
    }

    /// Number of candidates.
    pub fn len(&self) -> usize {
        self.status.len()
    }

    pub fn is_empty(&self) -> bool {
        self.status.is_empty()
    }
}

/// Why [`spawn_candidate_tracks`] refused its requests, or could not finish
/// them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpawnError {
    /// `offsets_uv` has `offsets` rows where `parents` has `parents` entries.
    OffsetsLength { offsets: usize, parents: usize },
    /// `patch_views` has `patch_views` entries where `parents` has `parents`.
    PatchViewsLength { patch_views: usize, parents: usize },
    /// `parents` names patch `parent`, past the cloud's `patches`.
    ParentOutOfRange { parent: u32, patches: usize },
    /// `parents` names patch `parent`, whose patch is a point at infinity.
    ParentAtInfinity { parent: u32 },
    /// `patch_views[candidate]` names image `view`, past the scene's `views`.
    ViewOutOfRange {
        candidate: usize,
        view: u32,
        views: usize,
    },
    /// `patch_views[candidate]` names image `view`, whose photograph has
    /// `channels` channels, where its first image, `first_view`, has a
    /// photograph of `first_channels`: the localization and the refinement
    /// compare a candidate's views with each other, which needs one channel
    /// count.
    ChannelCounts {
        candidate: usize,
        view: u32,
        channels: u32,
        first_view: u32,
        first_channels: u32,
    },
    /// A photograph could not be read, or `progress` was cancelled
    /// (`PhotographReadError::Cancelled`).
    Photograph(PhotographReadError),
    /// A buffer the localizer's search needs could not be allocated: its
    /// size grows as the square of [`SpawnParams::search`]
    /// ([`LocalizeError::OutOfMemory`]).
    OutOfMemory {
        /// What was asked for, in bytes.
        bytes: usize,
    },
}

impl std::fmt::Display for SpawnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpawnError::OffsetsLength { offsets, parents } => write!(
                f,
                "offsets_uv has {offsets} rows but parents has {parents} entries"
            ),
            SpawnError::PatchViewsLength {
                patch_views,
                parents,
            } => write!(
                f,
                "patch_views has {patch_views} entries but parents has {parents}"
            ),
            SpawnError::ParentOutOfRange { parent, patches } => write!(
                f,
                "parents contains {parent}, out of range for the cloud's {patches} patches"
            ),
            SpawnError::ParentAtInfinity { parent } => write!(
                f,
                "parents contains {parent}, whose patch is a point at infinity; \
                 candidate spawning displaces a frame in scene units and triangulates \
                 a finite position, so only finite parents can be spawned from"
            ),
            SpawnError::ViewOutOfRange {
                candidate,
                view,
                views,
            } => write!(
                f,
                "patch_views[{candidate}] contains image index {view} out of range for \
                 this scene's {views} views"
            ),
            SpawnError::ChannelCounts {
                candidate,
                view,
                channels,
                first_view,
                first_channels,
            } => write!(
                f,
                "patch_views[{candidate}] contains image index {view}, whose photograph has \
                 {channels} channels, where its first image index, {first_view}, has a \
                 photograph of {first_channels}; a candidate's views must have one channel count"
            ),
            SpawnError::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            SpawnError::OutOfMemory { bytes } => write!(
                f,
                "the localizer could not allocate {bytes} bytes for its search buffers"
            ),
        }
    }
}

impl std::error::Error for SpawnError {}

/// Check a [`spawn_candidate_tracks`] batch of `views` images before any of
/// it runs, returning the refusal that call would for anything but the
/// photographs' channel counts, which need the views themselves.
/// [`spawn_candidate_tracks`] runs this itself; a caller with costly work to
/// do before that call, such as building the image pyramids, can run it first
/// to refuse a malformed batch before that work.
///
/// # Errors
///
/// The [`SpawnError`] that [`spawn_candidate_tracks`] would return, but
/// [`SpawnError::ChannelCounts`].
pub fn check_spawn_requests(
    views: usize,
    cloud: &PatchCloud,
    parents: &[u32],
    offsets_uv: &[[f64; 2]],
    patch_views: &[Vec<u32>],
) -> Result<(), SpawnError> {
    let n = parents.len();
    if offsets_uv.len() != n {
        return Err(SpawnError::OffsetsLength {
            offsets: offsets_uv.len(),
            parents: n,
        });
    }
    if patch_views.len() != n {
        return Err(SpawnError::PatchViewsLength {
            patch_views: patch_views.len(),
            parents: n,
        });
    }
    for &parent in parents {
        // The offsets displace the frame in scene units and the output is a
        // triangulated 3D position; a point at infinity has neither, so an
        // infinity parent is a caller mistake rather than a candidate that
        // could fail a gate.
        match cloud.patches.get(parent as usize) {
            None => {
                return Err(SpawnError::ParentOutOfRange {
                    parent,
                    patches: cloud.len(),
                })
            }
            Some(patch) if patch.w == 0.0 => return Err(SpawnError::ParentAtInfinity { parent }),
            Some(_) => {}
        }
    }
    for (candidate, vs) in patch_views.iter().enumerate() {
        if let Some(&view) = vs.iter().find(|&&v| v as usize >= views) {
            return Err(SpawnError::ViewOutOfRange {
                candidate,
                view,
                views,
            });
        }
    }
    Ok(())
}

/// Spawn one candidate track per `(parent, offset)` request.
///
/// `views` is one [`ProjectedImage`] per image (indexed by image index);
/// `cloud` holds the parents, indexed by `parents`; `offsets_uv[i]` is
/// candidate `i`'s `(du, dv)` in units of its parent's half-extent vectors;
/// `patch_views[i]` lists the views candidate `i` is searched in (typically its
/// parent's). A repeated parent is fine — candidates are independent.
///
/// Every candidate goes through the batch kernels as **one** batch each (one
/// patch cloud, one localization call, one refinement call, one triangulation
/// call). The kernels parallelize internally, so this composition adds no
/// parallelism of its own, and its results are deterministic.
///
/// Candidates are built **finite** (`w = 1`): the offsets displace the frame in
/// scene units and the output is a triangulated 3D position, neither of which a
/// point at infinity has, so a parent at infinity is refused.
///
/// The photographs are read through `pool`, the region pool the caller made
/// for this call, which the localization and the refinement share.
/// `progress`'s cancel flag reaches every read, through `Progress::silenced`,
/// and nothing is reported through it.
///
/// # Errors
///
/// A [`SpawnError`], with nothing spawned, when `offsets_uv` or `patch_views`
/// is not parallel to `parents`, a parent index is out of range for `cloud` or
/// names a patch at infinity, a patch view is out of range for `views`, or the
/// photographs of one candidate's patch views differ in channel count, as a
/// grey and a colour photograph do ([`SpawnError::ChannelCounts`]); and
/// [`SpawnError::Photograph`] when a read of a photograph failed, and
/// [`SpawnError::OutOfMemory`] when a localizer search buffer, sized by
/// [`SpawnParams::search`], cannot be allocated.
#[allow(clippy::too_many_arguments)]
pub fn spawn_candidate_tracks(
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    cloud: &PatchCloud,
    parents: &[u32],
    offsets_uv: &[[f64; 2]],
    patch_views: &[Vec<u32>],
    params: &SpawnParams,
    progress: &Progress<'_>,
) -> Result<SpawnedTracks, SpawnError> {
    check_spawn_requests(views.len(), cloud, parents, offsets_uv, patch_views)?;
    // The localizer picks no reference among views of mixed channel counts,
    // and the refinement refuses them, so a candidate's views must agree.
    let channels = |view: u32| views[view as usize].source.channels();
    for (candidate, vs) in patch_views.iter().enumerate() {
        let Some(&first_view) = vs.first() else {
            continue;
        };
        let first_channels = channels(first_view);
        if let Some(&view) = vs.iter().find(|&&v| channels(v) != first_channels) {
            return Err(SpawnError::ChannelCounts {
                candidate,
                view,
                channels: channels(view),
                first_view,
                first_channels,
            });
        }
    }
    let n = parents.len();

    let mut out = SpawnedTracks::with_capacity(n);
    out.obs_offsets.push(0);
    if n == 0 {
        return Ok(out);
    }

    // ── The candidate cloud: each parent's frame translated to its own X_c ──
    let mut candidates = PatchCloud {
        patches: Vec::with_capacity(n),
        point_indexes: (0..n as u32).collect(),
    };
    for (i, &p) in parents.iter().enumerate() {
        let parent = cloud.patch(p as usize);
        let [du, dv] = offsets_uv[i];
        let center = parent.center
            + parent.u_axis * (du * parent.half_extent[0])
            + parent.v_axis * (dv * parent.half_extent[1]);
        candidates.patches.push(OrientedPatch::new(
            center,
            parent.u_axis,
            parent.v_axis,
            parent.half_extent,
        ));
    }

    // ── 1. Discrete localization, seeded at each view's projection of X_c ──
    let localize_params = KeypointLocalizeParams {
        resolution: params.resolution,
        search: params.search,
        max_shift_px: params.max_shift_px,
        ..KeypointLocalizeParams::default()
    };
    // A cancelled `progress` stops the localization with `Cancelled`, which
    // comes back as `SpawnError::Photograph`, as a read that failed does.
    let localized = localize_patch_cloud_keypoints(
        &candidates,
        views,
        pool,
        patch_views,
        None,
        None,
        None,
        &localize_params,
        &progress.silenced(),
    )
    .map_err(|e| match e {
        LocalizeError::Photograph(e) => SpawnError::Photograph(e),
        LocalizeError::Cancelled => SpawnError::Photograph(PhotographReadError::Cancelled),
        LocalizeError::OutOfMemory { bytes } => SpawnError::OutOfMemory { bytes },
        LocalizeError::Input(e) => {
            panic!("check_spawn_requests checked the views, with one candidate per patch: {e}")
        }
    })?;

    // The view floor decides what the later stages spend anything on: a candidate
    // below it gets an empty refinement/triangulation set and never renders again.
    let alive: Vec<bool> = localized
        .iter()
        .map(|l| l.views.len() as u32 >= params.min_views)
        .collect();

    // ── 2. Sub-pixel refinement, seeded at the localized keypoints ──
    let refine_sets: Vec<Vec<u32>> = localized
        .iter()
        .zip(&alive)
        .map(|(l, &ok)| if ok { l.views.clone() } else { Vec::new() })
        .collect();
    let observations: Vec<(Vec<u32>, Vec<[f64; 2]>)> = if params.refine_subpixel {
        let seeds: Vec<Vec<Option<[f64; 2]>>> = localized
            .iter()
            .zip(&alive)
            .map(|(l, &ok)| {
                if ok {
                    l.keypoints.iter().map(|&k| Some(k)).collect()
                } else {
                    Vec::new()
                }
            })
            .collect();
        // The reference the localizer aligned each candidate's views to, so the
        // refinement aligns them to the same render.
        let references: Vec<Option<usize>> = localized
            .iter()
            .map(|l| {
                l.reference
                    .and_then(|r| l.views.iter().position(|&v| v == r))
            })
            .collect();
        let refine_params = KeypointSubpixelParams {
            resolution: params.resolution,
            ..KeypointSubpixelParams::default()
        };
        refine_patch_cloud_keypoints(
            &candidates,
            views,
            pool,
            &refine_sets,
            Some(&seeds),
            Some(&references),
            None,
            &refine_params,
            &progress.silenced(),
        )
        .map_err(|e| {
            SpawnError::Photograph(e.expect_photograph(
                "the refinement's views are the localizer's kept views, one seed each, \
                 of one channel count",
            ))
        })?
        .into_iter()
        .map(|r| (r.views, r.keypoints))
        .collect()
    } else {
        localized
            .iter()
            .zip(&alive)
            .map(|(l, &ok)| {
                if ok {
                    (l.views.clone(), l.keypoints.clone())
                } else {
                    (Vec::new(), Vec::new())
                }
            })
            .collect()
    };

    // Observations go out in view-index order regardless of the order the caller
    // listed the patch views in, so the CSR layout is a stable contract.
    let observations: Vec<(Vec<u32>, Vec<[f64; 2]>)> = observations
        .into_iter()
        .map(|(v, k)| {
            let mut order: Vec<usize> = (0..v.len()).collect();
            order.sort_by_key(|&j| v[j]);
            (
                order.iter().map(|&j| v[j]).collect(),
                order.iter().map(|&j| k[j]).collect(),
            )
        })
        .collect();

    // ── 3. Triangulation from the refined keypoints' world rays ──
    let mut dirs: Vec<Vector3<f64>> = Vec::new();
    let mut centers: Vec<Point3<f64>> = Vec::new();
    let mut tri_offsets: Vec<usize> = Vec::with_capacity(n + 1);
    tri_offsets.push(0);
    for (obs_views, keypoints) in &observations {
        for (&image, &kp) in obs_views.iter().zip(keypoints) {
            let view = &views[image as usize];
            // A keypoint the lens maps no ray to casts none.
            let Some(ray) = view.camera.pixel_to_ray(kp[0], kp[1]) else {
                continue;
            };
            // Camera-to-world rotation carries the canonical (-Z forward) ray into
            // the world frame the triangulator solves in.
            let rot = view.cam_from_world.to_rotation_matrix();
            dirs.push(rot.transpose() * Vector3::new(ray[0], ray[1], ray[2]));
            centers.push(view.cam_from_world.inverse_translation_origin());
        }
        tri_offsets.push(dirs.len());
    }
    let triangulated = triangulate_batch(&dirs, &centers, &tri_offsets)
        .expect("a direction and a centre pushed together, offsets ascending over them");

    // ── 4. Gates, each recording its casualty ──
    const NAN3: [f64; 3] = [f64::NAN; 3];
    for i in 0..n {
        let c = candidates.patches[i].center;
        out.requested_centers.push([c.x, c.y, c.z]);
        let (obs_views, keypoints) = &observations[i];
        out.n_views.push(obs_views.len() as u32);

        if !alive[i] {
            out.status.push(SpawnStatus::TooFewViews as u8);
            out.positions.push(NAN3);
            out.reproj_rms_px.push(f64::NAN);
            out.obs_offsets.push(out.obs_view_indexes.len() as u32);
            continue;
        }

        // Everything below reached triangulation, so its observations are reported
        // whatever the verdict — that is what makes a casualty diagnosable.
        out.obs_view_indexes.extend_from_slice(obs_views);
        out.obs_keypoints_xy.extend_from_slice(keypoints);
        out.obs_offsets.push(out.obs_view_indexes.len() as u32);

        let tri = triangulated[i];
        let position = tri.point;
        // A degenerate solve (parallel rays, unobservable depth) reports an
        // infinite condition number; its "position" is the minimum-norm point in
        // the observable subspace, not a triangulation.
        if !position.coords.iter().all(|c| c.is_finite())
            || !tri.condition_number.is_finite()
            || !tri.in_front_of_all_cameras
        {
            out.status.push(SpawnStatus::BadTriangulation as u8);
            out.positions.push(NAN3);
            out.reproj_rms_px.push(f64::NAN);
            continue;
        }

        // RMS reprojection of the triangulated position against the keypoints that
        // produced it. A view the position no longer projects into at all (behind
        // the camera, or outside the model's domain) makes the RMS infinite, which
        // the gate below rejects.
        let mut sum_sq = 0.0_f64;
        for (&image, &kp) in obs_views.iter().zip(keypoints) {
            match project_unclipped(&views[image as usize], &position, 1.0) {
                Some((px, py)) => {
                    let [du, dv] = views[image as usize].camera.pixel_offset(kp, [px, py]);
                    sum_sq += du.powi(2) + dv.powi(2);
                }
                None => {
                    sum_sq = f64::INFINITY;
                    break;
                }
            }
        }
        let rms = (sum_sq / obs_views.len() as f64).sqrt();
        out.reproj_rms_px.push(rms);
        if rms > params.max_reproj_rms_px {
            out.status.push(SpawnStatus::HighReproj as u8);
            out.positions.push(NAN3);
            continue;
        }

        out.status.push(SpawnStatus::Spawned as u8);
        out.positions.push([position.x, position.y, position.z]);
    }

    Ok(out)
}

#[cfg(test)]
mod tests;
