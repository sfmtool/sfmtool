// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cluster half of [`super::ResectSource::TracksAndClusters`].
//!
//! Each cluster of a cluster-patches `.matches` file is used as a track of its
//! own. It is never joined to the reconstruction's tracks: it has no point
//! index, it is placed by triangulating its own members, and it reaches the
//! pose estimate beside the tracks as one more 2D–3D pair.
//!
//! A cluster gives a target image one pair when all of these hold:
//!
//! - it has exactly one kept member (`Reference` or `Kept`) in the target;
//! - it has kept members in at least two *non-target* posed images that have
//!   tracks; a member in an image with no track observation does not count;
//! - those members triangulate, at their images' stored poses, under the rules
//!   the held-out re-triangulation of the tracks uses (at least two usable
//!   rays, in front of every camera, an observable depth);
//! - the triangulated position agrees with every one of those members: it
//!   reprojects, at the member's image's stored pose, within the caller's
//!   pixel threshold of the member's refined position. A position behind a
//!   member's camera, or one that projects outside the member's frame, does
//!   not agree.
//!
//! The pair is the target member's refined position against that triangulated
//! position. Members in any target image never contribute a ray, so the
//! cluster's position is held out from the whole target set exactly as a
//! track's is.
//!
//! A member in an image with no tracks does not count because nothing in the
//! reconstruction corroborates that image's pose: no point it observes was
//! triangulated together with any other image. A group of such images can hold
//! poses that agree with each other and with nothing else, and clusters placed
//! from them can outnumber a target's tracks.
//!
//! A cluster with two or more kept members in the target does not say which of
//! its pixels the point is at, so it contributes nothing to that target.

use std::borrow::Cow;
use std::collections::HashMap;

use nalgebra::Vector3;
use sfmtool_matches_format::{ClusterMemberStatus, MatchesData};

use crate::reconstruction::SfmrReconstruction;
use crate::CameraIntrinsics;

use super::{triangulate_groups, Pose, ResectImageError};

/// Sightings of one cluster as `(image, refined pixel)`.
type Sightings = Vec<(usize, [f64; 2])>;

/// What the clusters gave one target, and what became of the clusters it has
/// a member in.
#[derive(Clone, Debug, Default)]
pub(super) struct TargetClusters {
    /// The target's cluster pairs, as `(target pixel, position)`.
    pub(super) pairs: Vec<([f64; 2], [f64; 3])>,
    /// Clusters with at least one kept member in this target.
    pub(super) considered: usize,
    /// Of those, the ones the member rules set aside: more than one kept
    /// member in this target, or kept members in fewer than two non-target
    /// posed images.
    pub(super) skipped: usize,
    /// Of those, the ones with kept members in two or more non-target posed
    /// images, but in fewer than two that have tracks.
    pub(super) untracked: usize,
    /// Of those, the ones whose members in tracked images did not triangulate.
    pub(super) failed: usize,
    /// Of those, the ones whose triangulated position lies farther than the
    /// threshold from one of the members it was triangulated from.
    pub(super) inconsistent: usize,
    /// Per non-target posed image, tracked or not: how many of the clusters
    /// with a kept member in this target also have one there, and how many of
    /// those have a kept member in no other non-target posed image. Every
    /// cluster counts here, whether or not the member rules set it aside.
    pub(super) shared: HashMap<usize, Shared>,
}

/// The clusters a target shares with one posed image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Shared {
    /// Clusters with a kept member in the target and one in the posed image.
    pub(super) clusters: usize,
    /// Of those, the ones with a kept member in no other non-target posed
    /// image. Such a cluster has members in one posed image only, so it cannot
    /// be triangulated and gives the target no pair.
    pub(super) only_there: usize,
}

impl TargetClusters {
    /// The posed image this target shares the most clusters with, with what it
    /// shares; the lowest image index breaks a tie. `None` when the target
    /// shares no cluster with any posed image.
    pub(super) fn busiest_neighbour(&self) -> Option<(usize, Shared)> {
        self.shared
            .iter()
            .map(|(&image, &shared)| (image, shared))
            .max_by(|a, b| a.1.clusters.cmp(&b.1.clusters).then(b.0.cmp(&a.0)))
    }
}

/// Whether a member's refined position is a claim about the world: the
/// cluster's reference, and the members refinement kept.
fn is_kept(status: u8) -> bool {
    matches!(
        ClusterMemberStatus::from_u8(status),
        Some(ClusterMemberStatus::Reference) | Some(ClusterMemberStatus::Kept)
    )
}

/// How many distinct images the sightings are in.
fn distinct_images(sightings: &Sightings) -> usize {
    let mut images: Vec<usize> = sightings.iter().map(|&(image, _)| image).collect();
    images.sort_unstable();
    images.dedup();
    images.len()
}

/// Gather every target's cluster pairs from `matches`, by target image index.
///
/// `is_target`, `posed_others` and `tracked` are per reconstruction image;
/// `tracked` says which images have at least one track observation. Each
/// cluster is triangulated at most once, however many targets it reaches.
/// `max_residual_px` is the self-consistency threshold: a triangulated cluster
/// with a member farther than this from its reprojection gives no pair.
pub(super) fn cluster_support(
    recon: &SfmrReconstruction,
    targets: &[usize],
    is_target: &[bool],
    posed_others: &[bool],
    tracked: &[bool],
    matches: &MatchesData,
    max_residual_px: f64,
) -> Result<HashMap<usize, TargetClusters>, ResectImageError> {
    let clusters = matches.clusters.as_ref().ok_or_else(|| {
        ResectImageError::Clusters("the .matches file has no clusters section".to_string())
    })?;
    let patches = matches.cluster_patches.as_ref().ok_or_else(|| {
        ResectImageError::Clusters(
            "the .matches file has no cluster patches section, so its clusters were never \
             refined"
                .to_string(),
        )
    })?;
    let positions = clusters.member_positions.as_ref().ok_or_else(|| {
        ResectImageError::Clusters("the .matches file carries no member positions".to_string())
    })?;

    // The file's images, by their index in the reconstruction. Names are the
    // only identity the two files share, and one of them may have been written
    // with Windows separators.
    let by_name: HashMap<String, usize> = recon
        .image_set
        .images
        .iter()
        .enumerate()
        .map(|(i, image)| (normalize(&image.name), i))
        .collect();
    let to_recon: Vec<Option<usize>> = matches
        .image_names
        .iter()
        .map(|name| by_name.get(&normalize(name)).copied())
        .collect();

    let mut targets_out: HashMap<usize, TargetClusters> = targets
        .iter()
        .map(|&t| (t, TargetClusters::default()))
        .collect();
    // Per cluster that passed the member rules for some target: its members in
    // tracked non-target images, and which targets it answers with which pixel.
    let mut candidates: Vec<(Sightings, Sightings)> = Vec::new();

    let starts = &clusters.cluster_starts;
    for c in 0..starts.len().saturating_sub(1) {
        let mut in_targets: Sightings = Vec::new();
        let mut others: Sightings = Vec::new();
        let mut untracked_others: Sightings = Vec::new();
        for m in starts[c] as usize..starts[c + 1] as usize {
            if !is_kept(patches.member_status[m]) {
                continue;
            }
            let Some(image) = to_recon
                .get(clusters.member_images[m] as usize)
                .copied()
                .flatten()
            else {
                continue;
            };
            let uv = [f64::from(positions[[m, 0]]), f64::from(positions[[m, 1]])];
            if is_target[image] {
                in_targets.push((image, uv));
            } else if posed_others[image] {
                if tracked[image] {
                    others.push((image, uv));
                } else {
                    untracked_others.push((image, uv));
                }
            }
        }
        if in_targets.is_empty() {
            continue;
        }
        let tracked_images = distinct_images(&others);
        let posed_images = tracked_images + distinct_images(&untracked_others);
        let mut posed_member_images: Vec<usize> = others
            .iter()
            .chain(&untracked_others)
            .map(|&(image, _)| image)
            .collect();
        posed_member_images.sort_unstable();
        posed_member_images.dedup();

        let mut answers: Sightings = Vec::new();
        let mut seen: Vec<usize> = in_targets.iter().map(|&(image, _)| image).collect();
        seen.sort_unstable();
        seen.dedup();
        for t in seen {
            let counts = targets_out.get_mut(&t).expect("a target");
            counts.considered += 1;
            for &image in &posed_member_images {
                let shared = counts.shared.entry(image).or_default();
                shared.clusters += 1;
                if posed_member_images.len() == 1 {
                    shared.only_there += 1;
                }
            }
            let mut mine = in_targets.iter().filter(|&&(image, _)| image == t);
            let first = mine.next().expect("the target has a member");
            if mine.next().is_some() || posed_images < 2 {
                counts.skipped += 1;
                continue;
            }
            if tracked_images < 2 {
                counts.untracked += 1;
                continue;
            }
            answers.push((t, first.1));
        }
        if !answers.is_empty() {
            candidates.push((others, answers));
        }
    }

    // One triangulation per candidate, at the tracked images' stored poses.
    let groups: Vec<Sightings> = candidates.iter().map(|c| c.0.clone()).collect();
    let no_replacement: Vec<Option<Pose>> = vec![None; recon.image_set.images.len()];
    let placed = triangulate_groups(recon, &groups, &no_replacement);
    let intrinsics = recon.image_set.all_image_intrinsics();

    for ((others, answers), position) in candidates.into_iter().zip(placed) {
        let Some(world) = position else {
            for (t, _) in answers {
                targets_out.get_mut(&t).expect("a target").failed += 1;
            }
            continue;
        };
        if worst_residual(recon, &intrinsics, &others, world) > max_residual_px {
            for (t, _) in answers {
                targets_out.get_mut(&t).expect("a target").inconsistent += 1;
            }
            continue;
        }
        for (t, uv) in answers {
            targets_out
                .get_mut(&t)
                .expect("a target")
                .pairs
                .push((uv, world));
        }
    }
    Ok(targets_out)
}

/// The largest distance, in pixels, between a member of `sightings` and where
/// `world` projects in that member's image ([`member_residual`]), through the
/// image's entry of `intrinsics`, the image set's `all_image_intrinsics`.
fn worst_residual(
    recon: &SfmrReconstruction,
    intrinsics: &[Cow<'_, CameraIntrinsics>],
    sightings: &Sightings,
    world: [f64; 3],
) -> f64 {
    sightings
        .iter()
        .map(|&(image, uv)| member_residual(recon, &intrinsics[image], image, uv, world))
        .fold(0.0, f64::max)
}

/// How far, in pixels, `world` projects from `uv` in image `image` at its
/// stored pose, through `camera`, the image's intrinsics.
///
/// Infinite when the point is behind the camera, when its projection falls
/// outside the frame, or when `uv` is not a finite pixel. "Behind" is judged
/// along the ray through `uv`, as the triangulation judges "in front", so a
/// fisheye wider than 180° keeps the points it can see beside its image plane.
pub(super) fn member_residual(
    recon: &SfmrReconstruction,
    camera: &CameraIntrinsics,
    image: usize,
    uv: [f64; 2],
    world: [f64; 3],
) -> f64 {
    let stored = &recon.image_set.images[image];
    let local = stored.quaternion_wxyz * Vector3::new(world[0], world[1], world[2])
        + stored.translation_xyz;
    // A keypoint the lens maps no ray to sees nothing.
    let Some(ray) = camera.pixel_to_ray(uv[0], uv[1]) else {
        return f64::INFINITY;
    };
    let along = local.dot(&Vector3::new(ray[0], ray[1], ray[2]));
    if along.is_nan() || along <= 0.0 {
        return f64::INFINITY;
    }
    match camera.ray_to_pixel([local.x, local.y, local.z]) {
        Some((u, v))
            if (0.0..=f64::from(camera.width)).contains(&u)
                && (0.0..=f64::from(camera.height)).contains(&v) =>
        {
            (u - uv[0]).hypot(v - uv[1])
        }
        _ => f64::INFINITY,
    }
}

/// One spelling of an image path: forward slashes, so a `.matches` file written
/// on Windows joins to a reconstruction written anywhere.
fn normalize(name: &str) -> String {
    name.replace('\\', "/")
}
