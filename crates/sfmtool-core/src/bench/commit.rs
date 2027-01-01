// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The commit: the one step that takes an editable track off the bench and into
//! the reconstruction.
//!
//! `specs/core/bench/editable-track.md` is the design. Everything else about the
//! bench leaves the reconstruction exactly as it was; this builds a
//! [`PointRecord`] out of the track's payload and its `in` observations and
//! makes one ordinary point edit with it.

use nalgebra::Vector3;

use crate::patch::observation_reading::observation_reading;

use crate::reconstruction::data::Point3D;
use crate::reconstruction::edited::{
    EditError, EditedReconstruction, PointMap, PointRecord, RecordObservation,
};
use crate::reconstruction::{carry_view_direction_term, PatchFrameEdit};

use super::track::{EditableTrack, Provenance, StageKind, TrackPayload};

/// What one commit wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitReport {
    /// The index the written point took, or, for a commit that changed
    /// nothing, the index of the point that already holds the track.
    pub point: u32,
    /// Whether anything was written. A track whose origin already holds
    /// exactly the record the commit would write is reported rather than
    /// refused, and the caller pushes no version for it.
    pub changed: bool,
    /// The index it replaced, which is now deleted, or `None` when the track
    /// had no origin that resolves and its point was appended -- and `None`
    /// for a commit that changed nothing, which deleted no index.
    pub replaced: Option<u32>,
    /// What the commit did to point indexes: the write, and the absorbed
    /// points' removal chained after it when there was one.
    ///
    /// A caller carrying a selection, a point id or an undo across the commit
    /// reads this rather than reassembling it from the fields above, and it is
    /// the same vocabulary every other edit answers in. A commit that changed
    /// nothing moved no index, which is the empty chain.
    pub map: PointMap,
    /// How many observations were written, which is how many were `in`.
    pub observation_count: usize,
}

impl CommitReport {
    /// The points the commit deleted because `in` observations had been pulled
    /// from them, ascending. A merge is what this list being non-empty means.
    pub fn absorbed(&self) -> &[u32] {
        match &self.map {
            PointMap::Chain(steps) => match steps.last() {
                Some(PointMap::Removed(absorbed)) => absorbed,
                _ => &[],
            },
            _ => &[],
        }
    }

    /// The sentence the log records, given the name the caller knows the
    /// reconstruction by.
    ///
    /// The node's name is the caller's because core has no scene: a
    /// reconstruction value does not know what it is called in a window or in a
    /// script's output.
    pub fn label(&self, node: &str) -> String {
        if !self.changed {
            return format!(
                "Committed track: no effect, point {} of {node} already holds it",
                self.point
            );
        }
        let mut text = format!(
            "Committed track: {} observations in {node}",
            self.observation_count
        );
        if let Some(replaced) = self.replaced {
            text.push_str(&format!(", replacing point {replaced}"));
        }
        let absorbed = self.absorbed().len();
        if absorbed > 0 {
            text.push_str(&format!(", absorbing {absorbed} points"));
        }
        text
    }
}

impl std::fmt::Display for CommitReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.label("the reconstruction"))
    }
}

/// Why a track could not be committed. Every variant names what did not hold,
/// because the caller is a button that has to say so in one sentence.
#[derive(Debug, Clone, PartialEq)]
pub enum CommitError {
    /// The track is a cluster. There is no position to store and the format has
    /// no row for a track that is not a point.
    ClusterStage,
    /// The reconstruction's observations are `.sift` feature indexes. An
    /// observation the localizer placed is a keypoint and not a feature index,
    /// so a track is committed to an `embedded_patches` reconstruction only.
    NotEmbeddedPatches,
    /// Fewer than two observations are `in`. One sighting fixes a bearing and
    /// no point, and none fixes nothing.
    TooFewObservations(usize),
    /// The track carries no position, so nothing has triangulated it yet.
    NoPosition,
    /// The reconstruction carries a patch frame per point and the track
    /// has none.
    NoPatchFrame,
    /// The reconstruction carries a patch bitmap per point and the track has
    /// none to commit: it has no bitmap, or only one for judging
    /// ([`TrackPayload::bitmap_for_judging`]). The next evaluation that
    /// renders the bitmap
    /// ([`evaluate_rendering_bitmap`](super::evaluate::evaluate_rendering_bitmap))
    /// makes one where at least two `in` rows carry a keypoint.
    NoBitmap,
    /// An `in` observation carries no keypoint, so there is no pixel to store
    /// for it.
    NoKeypoint {
        /// Which observation of the track.
        observation: usize,
        /// The image it names.
        image: u32,
    },
    /// An `in` observation names an image the reconstruction does not hold.
    ImageOutOfRange {
        /// The index named.
        image: u32,
        /// How many images the reconstruction holds.
        image_count: usize,
    },
    /// The record the commit built was refused by the overlay.
    Edit(EditError),
}

impl std::fmt::Display for CommitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CommitError::ClusterStage => write!(
                f,
                "the track is at the cluster stage; upgrade it before committing"
            ),
            CommitError::NotEmbeddedPatches => write!(
                f,
                "committing a track needs an embedded_patches reconstruction; \
                 this one's observations are .sift features"
            ),
            CommitError::TooFewObservations(n) => {
                write!(f, "{n} observations are in, and a point needs two or more")
            }
            CommitError::NoPosition => {
                write!(f, "the track has no position; fit it before committing")
            }
            CommitError::NoPatchFrame => write!(
                f,
                "the reconstruction stores a patch frame per point and the track has none"
            ),
            CommitError::NoBitmap => write!(
                f,
                "the reconstruction stores a patch bitmap per point and the track has none to \
                 commit; an evaluation that renders the bitmap (SfM Explorer's live \
                 evaluation does) makes one once two in rows carry a keypoint"
            ),
            CommitError::NoKeypoint { observation, image } => write!(
                f,
                "observation {observation}, in image {image}, has no keypoint to store"
            ),
            CommitError::ImageOutOfRange { image, image_count } => write!(
                f,
                "image {image} is past the {image_count} images of the reconstruction"
            ),
            CommitError::Edit(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CommitError {}

impl From<EditError> for CommitError {
    fn from(e: EditError) -> Self {
        CommitError::Edit(e)
    }
}

/// Write `track` into `edited` as one point.
///
/// The record is the track's payload plus its `in` observations' keypoints: the
/// coordinate it carries, the patch frame it stands on, the patch bitmap, the
/// colour read from that bitmap's centre where it carries colour, the normal
/// the patch frame states, and one
/// observation per `in` observation with its keypoint and, in
/// `observation_confidence` where the column exists, its blur-matched score against
/// the stored bitmap
/// ([`TrackMeasurement::blur_matched_zncc`](super::track::TrackMeasurement::blur_matched_zncc)),
/// clamped to `0 ..= 1` and scaled to a byte (`0` where the row has no score,
/// `255` for the reference observation).
///
/// **A bearing commits as a bearing.** The point's `w` is the patch frame's, so a
/// track the classification put at infinity is written as the `w = 0` row it is:
/// its coordinate is the unit direction, and its normal and normal confidence
/// are zero, which is what the format states for such a row. Nothing here
/// re-decides which it is -- that was settled by the fit that wrote the patch frame.
///
/// With **no origin that resolves**, the point is appended. With **an origin
/// that resolves** in this value, it takes that point's place, which is what
/// makes putting a point on the bench and committing it a modification rather
/// than a duplication. An origin whose point this value no longer holds is an
/// origin that names nothing, and the commit creates rather than refusing: the
/// person is looking at a track, and the point it came from has been deleted
/// under it.
///
/// **`in` observations pulled from other points absorb them.** An `in`
/// observation whose provenance names a point other than the origin means that
/// point's sighting now belongs to this track, and a reconstruction should not
/// hold two points for one surface, so that point is deleted. A candidate or an
/// `out` observation pulled from a point leaves that point alone. The patches
/// whose parent was an absorbed point's patch then have this point's as their
/// parent, and this point's patch keeps the origin's parent, or the nearest
/// ancestor of it that is not absorbed and is not inside an absorbed patch
/// ([`PointSet::patch_parent_point_indexes`]). With no origin that resolves it
/// has no parent.
///
/// [`PointSet::patch_parent_point_indexes`]: crate::reconstruction::PointSet::patch_parent_point_indexes
///
/// **A commit that would change nothing writes nothing.** Where the origin
/// resolves, holds exactly the record this would write -- every column, exactly
/// ([`PointRecord::agrees_with`]) -- and there is nothing left to absorb, the
/// value comes back as it stands with `changed: false` and `point` naming the
/// point that already holds the track. Committing the same track twice
/// otherwise deletes a point and re-adds an identical one at a new index for
/// every press of the button. The exception is an origin whose reference
/// observation only the display render picked
/// ([`PointRecord::display_only_reference`]): a commit saves the reference the
/// bench holds, so that origin is written again with the mark cleared, and a
/// save then writes its reference rather than `-1`.
///
/// Nothing here triangulates. The track commits with the position it carries,
/// and a track that carries none refuses naming the fit as the step that
/// is missing, so the record that is written is one the numbers on screen
/// describe.
///
/// The base behind `edited`'s `Arc` is not written: the returned value shares
/// it.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{commit, EditableTrack};
/// # use sfmtool_core::EditedReconstruction;
/// # fn run(edited: &EditedReconstruction, track: &EditableTrack)
/// # -> Result<(), Box<dyn std::error::Error>> {
/// let (next, report) = commit(edited, track)?;
/// println!("{}", report.label("bull"));
/// let settled = track.with_origin(1, report.point);
/// # let _ = (next, settled);
/// # Ok(())
/// # }
/// ```
pub fn commit(
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> Result<(EditedReconstruction, CommitReport), CommitError> {
    let record = point_record(edited, track)?;
    let observation_count = record.observations.len();

    // ---- The edit ----
    let origin = live_origin(edited, track);

    // ---- The points the kept observations were pulled from ----
    //
    // Read before the write, because what is still live here is what the write
    // would absorb -- and a commit with something left to absorb is a change
    // whatever the origin's own record says.
    let absorbed = absorbed_points(edited, track, origin);

    // ---- The commit that changes nothing ----
    //
    // The origin's own record, column for column, against the one above. A
    // track with something to absorb has an edit to make whatever the two say.
    // So has an origin whose reference only the display render picked: the
    // commit saves the reference the bench holds, which the mark would save
    // as `-1`.
    if let Some(point) = origin.filter(|_| absorbed.is_empty()) {
        let held = edited
            .point(point)
            .expect("the origin resolves")
            .to_record();
        if held.agrees_with(&record) && !held.display_only_reference {
            return Ok((
                edited.clone(),
                CommitReport {
                    point,
                    changed: false,
                    replaced: None,
                    // No index moved, which is the chain of no steps.
                    map: PointMap::Chain(Vec::new()),
                    observation_count,
                },
            ));
        }
    }

    let mut next = edited.clone();
    let (point, written) = match origin {
        Some(replaced) => {
            let point = next.replace_point_by(replaced, record, term_edit(&absorbed))?;
            (point, PointMap::Replaced(vec![(replaced, point)]))
        }
        None => {
            let point = next.add_point(record)?;
            (point, PointMap::Created(vec![point]))
        }
    };

    // The patches inside an absorbed point's patch are then inside this one's.
    next.join_points(point, &absorbed)
        .expect("live above, and a point edit leaves other indexes alone");

    // The write first, then what it absorbed: the absorbed indexes are the ones
    // this value held before the write, and a point edit leaves indexes where
    // they were, so the two steps compose in the order they were applied.
    let map = if absorbed.is_empty() {
        written
    } else {
        PointMap::Chain(vec![written, PointMap::Removed(absorbed)])
    };

    Ok((
        next,
        CommitReport {
            point,
            changed: true,
            replaced: origin,
            map,
            observation_count,
        },
    ))
}

/// The point `track` was read from, where `edited` still holds it: the one a
/// commit replaces.
fn live_origin(edited: &EditedReconstruction, track: &EditableTrack) -> Option<u32> {
    let origin = track.origin.map(|o| o.point);
    origin.filter(|&p| edited.point(p).is_some())
}

/// The points, other than `origin`, that a commit of `track` absorbs:
/// those its `in` observations were pulled from, ascending and each once.
///
/// A point another version already deleted is nothing to absorb, and a commit
/// is not the place to complain about it.
fn absorbed_points(
    edited: &EditedReconstruction,
    track: &EditableTrack,
    origin: Option<u32>,
) -> Vec<u32> {
    let mut absorbed: Vec<u32> = (track.in_observations().iter())
        .filter_map(|&i| match track.observations[i].provenance {
            Provenance::Point { point } => Some(point),
            _ => None,
        })
        .filter(|&point| Some(point) != origin && edited.point(point).is_some())
        .collect();
    absorbed.sort_unstable();
    absorbed.dedup();
    absorbed
}

/// How the patch a commit writes came from the point it replaces, for that
/// point's view-direction term: a track that absorbs other points is a merge,
/// and no one of the points' terms is that of the merged patch.
fn term_edit(absorbed: &[u32]) -> Option<PatchFrameEdit> {
    absorbed.is_empty().then_some(PatchFrameEdit::Compared)
}

/// The view-direction term the point [`commit`] writes for `track` into
/// `edited` has: that of the point the track was read from, carried into the
/// track's patch frame as it stands ([`carry_view_direction_term`]).
///
/// `None` where the commit leaves the point with no term: the track's point
/// has none or is gone, the patch changed size, the track absorbs another
/// point, or it has no patch frame. It asks nothing else of the track, so a
/// track [`commit`] refuses for want of a bitmap or a second observation
/// still has the term of its patch.
///
/// ```no_run
/// # use sfmtool_core::bench::{committed_view_direction_term, EditableTrack};
/// # use sfmtool_core::reconstruction::view_direction_term_size_stops;
/// # use sfmtool_core::EditedReconstruction;
/// # fn run(edited: &EditedReconstruction, track: &EditableTrack) {
/// if let Some(term) = committed_view_direction_term(edited, track) {
///     println!("{:.2} stops", view_direction_term_size_stops(term));
/// }
/// # }
/// ```
pub fn committed_view_direction_term(
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> Option<[f32; 3]> {
    let index = live_origin(edited, track)?;
    let origin = edited.point(index)?;
    let term = origin.view_direction_term()?;
    let edit = term_edit(&absorbed_points(edited, track, Some(index)))?;
    carry_view_direction_term(
        Some(term),
        &origin.stored_patch_frame()?,
        &super::patch_surface::stored_frame(track.track()?)?,
        edit,
    )
}

/// The [`PointRecord`] [`commit`] writes for `track` into `edited`, built and
/// not applied: the validation and the record, with no edit.
///
/// [`commit`] calls this before its `replace_point` or `add_point`, and
/// [`refit_points`](super::refit_points::refit_points) calls it for every
/// point it fits, so the two write one record for one track. The record's
/// constraint is free, as a commit writes it; a caller that keeps a point's
/// constraint replaces it.
///
/// It reads only which columns `edited`'s base carries, its image count and
/// its readings' options, so a value with an empty overlay gives it all it
/// reads.
pub(crate) fn point_record(
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> Result<PointRecord, CommitError> {
    // The cheap refusals first, so a caller greying a button gets the same
    // answers without building anything.
    let payload: &TrackPayload = match track.stage_kind() {
        StageKind::Cluster => return Err(CommitError::ClusterStage),
        StageKind::Track => track.track().expect("the track stage carries a payload"),
    };
    if edited.has_feature_indexes() {
        return Err(CommitError::NotEmbeddedPatches);
    }
    let kept = track.in_observations();
    if kept.len() < 2 {
        return Err(CommitError::TooFewObservations(kept.len()));
    }
    let position = payload.position.ok_or(CommitError::NoPosition)?;
    if edited.has_patch_frames() && payload.patch_frame.is_none() {
        return Err(CommitError::NoPatchFrame);
    }
    if edited.has_patch_bitmaps() && payload.committable_bitmap().is_none() {
        return Err(CommitError::NoBitmap);
    }
    let image_count = edited.image_count();

    // ---- The track, in image order ----
    //
    // A stored track is in image order and every reader of one relies on that,
    // so the observations are sorted here rather than left in the order the
    // person happened to add them to the bench.
    let mut rows: Vec<(u32, usize)> = kept
        .iter()
        .map(|&i| (track.observations[i].image, i))
        .collect();
    rows.sort_by_key(|&(image, i)| (image, i));
    // The rows' readings are the evaluation's, under the options each row's
    // tile was rendered and read with. The record stands under the value's
    // options where it has readings, else under the first row's; a row read
    // under other options is written with nothing measured, so no column
    // mixes them. The scores are against the bitmap the evaluation read,
    // which is the one written only where the commit writes a bitmap.
    let record_options = edited.observation_reading_options().or_else(|| {
        kept.iter()
            .find_map(|&i| track.observations[i].track.as_ref()?.reading_options)
    });
    let scores_stored = edited.has_patch_bitmaps() && payload.committable_bitmap().is_some();
    let mut observations = Vec::with_capacity(rows.len());
    for &(image, i) in &rows {
        if image as usize >= image_count {
            return Err(CommitError::ImageOutOfRange { image, image_count });
        }
        let measurement = track.observations[i]
            .track
            .as_ref()
            .ok_or(CommitError::NoKeypoint {
                observation: i,
                image,
            })?;
        let keypoint = measurement.keypoint.ok_or(CommitError::NoKeypoint {
            observation: i,
            image,
        })?;
        observations.push(RecordObservation {
            image_index: image,
            feature_index: None,
            keypoint_xy: edited.has_keypoints().then_some(keypoint),
            // `0` is reserved for "unmeasured"; a measured score, however low,
            // is stored in `1..=255`, by the function Add Image to Tracks uses.
            confidence: edited.has_observation_confidence().then(|| {
                measurement
                    .blur_matched_zncc
                    .map_or(0, crate::reconstruction::data::observation_confidence_byte)
            }),
            reading: Some(
                if record_options.is_some() && measurement.reading_options == record_options {
                    measurement_reading(measurement, scores_stored)
                } else {
                    crate::reconstruction::ObservationReading::NOT_MEASURED
                },
            ),
            // Stated below with the track's patch surface where it carries
            // one.
            patch_visibility_y_x_bits: None,
        });
    }

    // ---- The point the record stands on ----
    let patch_frame = payload.patch_frame.as_ref();
    // The track's own flag rather than the patch frame's `w`. A track put on the bench
    // from a `sift_files` reconstruction has no patch frame at all, and a bearing
    // it came from is still a bearing: reading the patch frame would commit it back as
    // a place one unit from the world origin.
    let at_infinity = payload.at_infinity;
    // A `w = 0` row carries a zero normal: the format states it, and the two
    // conversions across the boundary hold to it -- a bearing's patch frame is tangent
    // to the direction sphere and its cross product is the bearing itself, which
    // says nothing about a surface. The confidence goes to zero with it, because
    // the format keeps the two coherent. A target that holds no normals gets
    // zero too: its points have no normal column, and a frame normal would be
    // a value the target does not carry.
    let normal = if edited.base.point_set.has_normals {
        patch_frame
            .filter(|_| !at_infinity)
            .map_or_else(Vector3::zeros, |patch| {
                let n = patch.normal();
                Vector3::new(n.x as f32, n.y as f32, n.z as f32)
            })
    } else {
        Vector3::zeros()
    };
    let mut record = PointRecord {
        point: Point3D {
            position,
            w: if at_infinity { 0.0 } else { 1.0 },
            color: bitmap_color(payload),
            rms_reprojection_error: rms_reprojection_error(track, &kept),
            normal,
        },
        observations,
        patch_u_halfvec: patch_frame
            .filter(|_| edited.has_patch_frames())
            .map(|patch| patch.stored_halfvecs()[0]),
        patch_v_halfvec: patch_frame
            .filter(|_| edited.has_patch_frames())
            .map(|patch| patch.stored_halfvecs()[1]),
        patch_bitmap: edited.has_patch_bitmaps().then(|| {
            payload
                .committable_bitmap()
                .cloned()
                .expect("checked above")
        }),
        // Stated below where the track carries a patch surface.
        patch_height_codes_y_x: None,
        patch_surface_status: None,
        normal_confidence: edited.has_normal_confidence().then(|| {
            if at_infinity {
                0
            } else {
                payload.normal_confidence.unwrap_or(0)
            }
        }),
        // A committed track states nothing about a distance a caller owns, so
        // its point is free.
        constraint: edited.has_point_constraints().then_some((
            sfmtool_sfmr_format::POINT_CONSTRAINT_FREE,
            f64::NAN,
            sfmtool_sfmr_format::NO_REFERENCE_IMAGE,
        )),
        // The track's reference observation: its place in the sorted track.
        // With a bitmap it is the observation the bitmap is the render of (a
        // fused mean an older file stores names none, and so does a bitmap
        // for judging); without
        // one, the reference the track carries: the row a held reference
        // names, or one a step made stale. After an unpin that hands the
        // reference to the rule, the bitmap stays until the next render, so
        // the reference written is still the row it is the render of. A
        // reference whose observation is not `in` was dropped by the step that
        // turned it out, so `rows` holds it; a reference set by hand on a row
        // that is not `in` is written as none.
        reference_observation: edited.has_reference_observations().then(|| {
            payload
                .reference
                .and_then(|r| rows.iter().position(|&(_, i)| i == r))
                .map_or(sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION, |k| k as i32)
        }),
        display_only_reference: false,
        reading_options: record_options,
    };
    // The track's patch surface, carried into the frame the record states,
    // where the value holds patch surfaces at its resolution. A track that
    // carries none states none: the point a commit replaces then has its
    // rows carried into the record's frame by the rule every edit follows,
    // and a new point is unmeasured.
    let resolution = edited
        .base
        .point_set
        .patch_surface()
        .map(|surface| surface.resolution);
    if let Some(surface) = payload
        .patch_surface
        .as_ref()
        .filter(|surface| Some(surface.resolution) == resolution)
    {
        surface.state_in(&mut record);
    }
    // A patch file's visibility rows are per observation, while the bench's
    // surface is per image. A track read from a patch file carries those
    // rows, and its commit writes them back per observation; an ordinary
    // track has none, so its commit keeps the per-image rows above.
    if record.patch_surface_status.is_some() {
        if let Some(file_rows) = payload
            .patch_file_rows
            .as_ref()
            .filter(|rows| rows.apply_on_commit)
        {
            if super::patch_surface::stored_frame(payload) == Some(file_rows.frame) {
                for (k, observation) in record.observations.iter_mut().enumerate() {
                    let Some(&(_, track_index)) = rows.get(k) else {
                        continue;
                    };
                    if let Some(Some(bits)) = file_rows.rows.get(track_index) {
                        observation.patch_visibility_y_x_bits = Some(bits.clone());
                    }
                }
            }
        }
    }
    Ok(record)
}

/// The colour the committed point carries: the colour the payload states when
/// it is explicit, else the centre of the patch bitmap when there is one and
/// its centre carries colour, and the colour the payload carries otherwise.
///
/// A track read from a patch file carries its colour explicitly
/// ([`TrackPayload::color_is_explicit`]), because the file states it and its
/// bitmap's centre need not equal it. Every other track reads the colour from
/// its bitmap: the bitmap is the reference view's render, or a fused mean an
/// older file stores, so its centre is the colour one photograph (or that
/// mean) shows at the point, and the point's colour agrees with its own
/// bitmap. A centre whose alpha is `0` carries no colour: through a measured
/// patch surface it can be a texel the reference does not see, and the point
/// then keeps the colour it had, as a writer that renders it again keeps it.
fn bitmap_color(payload: &TrackPayload) -> [u8; 3] {
    if payload.color_is_explicit {
        return payload.color;
    }
    let Some(bitmap) = payload.committable_bitmap() else {
        return payload.color;
    };
    let shape = bitmap.shape();
    if shape[0] == 0 || shape[1] == 0 || shape[2] == 0 {
        return payload.color;
    }
    let (row, col) = (shape[0] / 2, shape[1] / 2);
    if (shape[2] == 2 || shape[2] == 4) && bitmap[[row, col, shape[2] - 1]] == 0 {
        return payload.color;
    }
    let mut color = [0u8; 3];
    for (c, out) in color.iter_mut().enumerate() {
        let channel = if shape[2] >= 3 { c } else { 0 };
        *out = bitmap[[row, col, channel]];
    }
    color
}

/// The `rms_reprojection_error` of the committed point: the root mean square
/// of what the last evaluation measured at each `in` observation.
///
/// The value is a root-mean-square pixel reprojection error, and the track
/// stage has measured each observation's error against the position the commit
/// is about to write, so the number is there to be carried across rather than
/// left at zero. It is the same number Track View's header shows for the
/// track. Zero is what a point with nothing measured gets, which is the same
/// thing `recompute_point_errors` leaves on a point no observation could be
/// scored for.
fn rms_reprojection_error(track: &EditableTrack, kept: &[usize]) -> f32 {
    let measured: Vec<f64> = kept
        .iter()
        .filter_map(|&i| track.observations[i].track.as_ref())
        .filter_map(|m| m.reprojection_error)
        .filter(|e| e.is_finite())
        .collect();
    if measured.is_empty() {
        return 0.0;
    }
    (measured.iter().map(|e| e * e).sum::<f64>() / measured.len() as f64).sqrt() as f32
}

/// The row of readings a commit stores for an observation: what its last
/// evaluation read on its render at the keypoint the commit writes, the
/// self-similarity ellipse, the viewing angle, the tilt direction and the zoom
/// ([`observation_reading`]), with its plain and blur-matched scores against
/// the stored bitmap where `with_scores`, `NaN` where the row has none.
///
/// A row put on the bench from a committed point carries the readings the
/// point stored until its first evaluation, so committing it again writes the
/// same row.
pub fn measurement_reading(
    measurement: &super::track::TrackMeasurement,
    with_scores: bool,
) -> crate::reconstruction::ObservationReading {
    let scores = (with_scores
        && (measurement.plain_zncc.is_some() || measurement.blur_matched_zncc.is_some()))
    .then(|| {
        (
            measurement.plain_zncc.unwrap_or(f64::NAN),
            measurement.blur_matched_zncc.unwrap_or(f64::NAN),
        )
    });
    observation_reading(
        measurement
            .zncc_self_similarity_ellipse
            .as_ref()
            .map(|e| &e.grid_px),
        measurement.viewing_angle_deg,
        measurement.tilt_direction_deg,
        measurement.zoom,
        scores,
    )
}
