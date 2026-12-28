// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! An [`EditedReconstruction`]: a shared immutable base plus the point edits
//! made on top of it, and the materialisation that turns the pair back into a
//! plain [`SfmrReconstruction`].
//!
//! [`PointMap`] is what one edit says it did to point indexes, whatever kind of
//! edit it was: a whole-value edit's [`RowMap`] is one of its cases, and a
//! caller carrying an index across an edit reads every case the same way.
//!
//! `specs/core/reconstruction/edited-reconstruction.md` is the design; this
//! module is the whole of it, apart from the `.sfmr` writer's hashing, which
//! `sfmtool_sfmr_format::content_hash_of` supplies.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use ndarray::{Array1, Array2, Array3, Array4, ArrayView3, Axis};
use xxhash_rust::xxh3::Xxh3;

use sfmtool_archive_io::format_hash;
use sfmtool_sfmr_format::{
    AnnotationsData, ContentHash, MeasurementsData, PatchSurfaceStatus, SfmrError,
    NO_REFERENCE_IMAGE, NO_REFERENCE_OBSERVATION, POINT_CONSTRAINT_FREE, POINT_CONSTRAINT_HELD,
    POINT_CONSTRAINT_RANGED,
};

use crate::camera::sampler::RegionPool;
use crate::camera::PhotographReadError;
use crate::patch::cloud::{split_halfvec, OrientedPatch};
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::{Cancelled, Progress};

use super::data::{
    carry_patch_surface_rows, carry_view_direction_term, carry_visibility_row, ImageSet,
    ObservationReading, ObservationReadings, ObservationSource, OldPatchRows, PatchFrameEdit,
    PatchSurfaceCarry, Point3D, PointConstraintColumns, PointSet, ReconstructionError,
    SfmrReconstruction, StoredPatchFrame, TrackObservation,
};
use super::inconsistent_colour::{
    can_clear_inconsistent_colour, ClearInconsistentColourError, ClearInconsistentColourOptions,
    ColourTest,
};

mod row_map;

pub use row_map::RowMap;

/// Why an edit was refused. Every variant names the index or the column that
/// did not hold, because a caller building a record has no other way to tell
/// which of its many parallel pieces was wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditError {
    /// The edited index names no live point: past the end, or already deleted.
    NoSuchPoint(u32),
    /// An observation names an image the base's image set does not hold.
    ImageOutOfRange {
        /// Which observation of the record.
        observation: usize,
        /// The image index it named.
        image_index: u32,
        /// How many images the base holds.
        image_count: usize,
    },
    /// The record carries a column the base does not, or omits one it does.
    /// An addition set never introduces or removes a column.
    ColumnMismatch {
        /// The column's name, as the point set spells it.
        column: &'static str,
        /// Whether the base carries it.
        base_has: bool,
    },
    /// A record with no observations. A point that nothing sees is not a point.
    NoObservations,
    /// A patch bitmap whose resolution is not the base's.
    PatchBitmapShape {
        /// The record's `(rows, cols, channels)`.
        got: (usize, usize, usize),
        /// The base's.
        expected: (usize, usize, usize),
    },
    /// A record's patch surface rows that are not the base's shape, or that
    /// break a rule of the format for the record's patch. The message names
    /// which.
    PatchSurface(String),
    /// A constraint code the format does not define.
    UnknownConstraint(u8),
    /// A constraint whose reference image the base's image set does not hold.
    ConstraintImageOutOfRange(u32),
    /// A reference observation that is neither `-1` nor an index into the
    /// record's observations.
    ReferenceObservationOutOfRange {
        /// The record's reference observation.
        reference: i32,
        /// How many observations the record carries.
        observations: usize,
    },
    /// [`RowMap::by_scan`] was given an image map that is not one entry per
    /// image of the *before* reconstruction.
    ScanImageMap {
        /// The map's length.
        got: usize,
        /// The before reconstruction's image count.
        expected: usize,
    },
}

impl std::fmt::Display for EditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EditError::NoSuchPoint(i) => write!(f, "no live point at edited index {i}"),
            EditError::ImageOutOfRange {
                observation,
                image_index,
                image_count,
            } => write!(
                f,
                "observation {observation} names image {image_index}, past the {image_count} \
                 images of the base"
            ),
            EditError::ColumnMismatch { column, base_has } => {
                if *base_has {
                    write!(f, "the base carries '{column}' and the record does not")
                } else {
                    write!(f, "the record carries '{column}' and the base does not")
                }
            }
            EditError::NoObservations => write!(f, "a point record carries no observations"),
            EditError::PatchBitmapShape { got, expected } => write!(
                f,
                "patch bitmap is {got:?}, and the base's bitmaps are {expected:?}"
            ),
            EditError::PatchSurface(message) => write!(f, "patch surface: {message}"),
            EditError::UnknownConstraint(k) => write!(f, "constraint {k} is not defined"),
            EditError::ConstraintImageOutOfRange(i) => {
                write!(
                    f,
                    "constraint measures its distance from image {i}, which the base \
                          does not hold"
                )
            }
            EditError::ReferenceObservationOutOfRange {
                reference,
                observations,
            } => write!(
                f,
                "reference observation {reference} is neither -1 nor one of the record's \
                 {observations} observations"
            ),
            EditError::ScanImageMap { got, expected } => write!(
                f,
                "the image map has {got} entries and the original reconstruction has \
                 {expected} images"
            ),
        }
    }
}

impl std::error::Error for EditError {}

/// One observation of a [`PointRecord`]: the image that sees the point, and
/// whatever the base's columns say about that sighting.
///
/// It names no point index. An observation's point is the record it belongs to,
/// and the index that identifies that point differs between the overlay and the
/// materialisation, so carrying one here would be a second answer to a question
/// the record already answers.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordObservation {
    /// The image, as an index into the base's image set.
    pub image_index: u32,
    /// The `.sift` feature this observation is, for a `sift_files` base.
    pub feature_index: Option<u32>,
    /// The sub-pixel `(u, v)`, when the base carries the inline column.
    pub keypoint_xy: Option<[f32; 2]>,
    /// The photometric-sharpness confidence, when the base carries the column.
    pub confidence: Option<u8>,
    /// The observation's readings on its own render, when the base carries
    /// them ([`PointSet::observation_readings`]).
    pub reading: Option<crate::reconstruction::ObservationReading>,
    /// The observation's packed visibility bits, `⌈R² / 8⌉` bytes, when the
    /// base carries the patch surface ([`PointSet::patch_surface`]). Stated
    /// bits are stored as stated, as [`PointRecord::patch_height_codes_y_x`] says.
    /// `None` says nothing about them: an edit that replaces a point gives
    /// such an observation the bits of the point's observation of the same
    /// image and feature where it keeps or resamples the measured patch, and
    /// the default row otherwise.
    pub patch_visibility_y_x_bits: Option<Vec<u8>>,
}

/// A whole point: its geometry, its whole track, and every per-point column the
/// base carries.
///
/// This is the unit a point edit trades in. Delete-and-re-add means a
/// modification is expressed as a complete record rather than as a diff, so
/// there is one code path for "a point that changed" whatever changed about it,
/// and no partial state in which a track and a per-observation column disagree.
#[derive(Debug, Clone, PartialEq)]
pub struct PointRecord {
    /// Position, colour, error and normal.
    pub point: Point3D,
    /// The whole track. A record read from a value lists it in the order it
    /// is stored; [`EditedReconstruction::replace_point`] and
    /// [`EditedReconstruction::add_point`] store it in image order, whatever
    /// order it is given in.
    pub observations: Vec<RecordObservation>,
    /// The patch frame's in-plane half-vectors, when the base carries them.
    pub patch_u_halfvec: Option<[f32; 3]>,
    /// The other half-vector; present exactly when `patch_u_halfvec` is.
    pub patch_v_halfvec: Option<[f32; 3]>,
    /// The `(R, R, 4)` patch bitmap, when the base carries the column.
    pub patch_bitmap: Option<Array3<u8>>,
    /// The `(R, R)` height field of the patch surface, when the base carries
    /// it ([`PointSet::patch_surface`]). A stated row is the record's
    /// statement about its own patch frame, and an edit stores it as stated,
    /// with the status [`Self::patch_surface_status`] gives it. `None` says
    /// nothing about it: an edit that replaces a point carries the point's
    /// own rows into the record's patch frame by the rule every edit follows
    /// ([`carry_patch_surface_rows`]), and a new point is unmeasured.
    ///
    /// [`PointView::to_record`] states the point's rows and status, so a
    /// caller that changes the patch frame of a record it read (its position,
    /// `w`, `u` or `v`) calls [`Self::clear_patch_surface`] before writing it
    /// back, or the old rows are stored against the new frame.
    pub patch_height_codes_y_x: Option<Array2<i8>>,
    /// The status of the patch surface, when the base carries it; what a
    /// record states is stored as stated or refused. Beside a stated
    /// [`Self::patch_height_codes_y_x`], `None` and [`PatchSurfaceStatus::Measured`]
    /// state a measured surface, except for a point the record's patch frame
    /// gives no patch surface, which `None` leaves unmeasured;
    /// [`PatchSurfaceStatus::Unmeasured`] states an unmeasured one, whose
    /// stated rows must then be the default rows. Without a height row,
    /// [`PatchSurfaceStatus::Unmeasured`] makes the point unmeasured with the
    /// default rows (zero rows where it has no patch surface), which is how a
    /// caller forgets a patch's surface; [`PatchSurfaceStatus::Measured`] is
    /// accepted where the rule every edit follows keeps, negates or resamples
    /// the replaced point's measured rows, and refused with
    /// [`EditError::PatchSurface`] where the rule would leave the patch
    /// unmeasured; and `None` leaves the status, with the rows, to the rule.
    pub patch_surface_status: Option<PatchSurfaceStatus>,
    /// Confidence in the normal, when the base carries the column.
    pub normal_confidence: Option<u8>,
    /// The constraint triple `(constraint, distance, reference image)`, when the
    /// base carries the columns.
    pub constraint: Option<(u8, f64, u32)>,
    /// Which of [`Self::observations`] the patch bitmap is, or is to be,
    /// rendered from, as an index into them, or `-1` for no reference chosen,
    /// when the base carries the column (`tracks/reference_observations`,
    /// present with the patch frame).
    pub reference_observation: Option<i32>,
    /// Whether [`Self::reference_observation`] is a pick only the display
    /// render made ([`PointSet::display_only_references`]), which a save writes
    /// as `-1`. Carried so that a point rewritten through
    /// [`EditedReconstruction::replace_point`] keeps the mark, as the same edit
    /// made in place does. Not compared by [`Self::agrees_with`]: a record
    /// that agrees leaves the point untouched, mark and all.
    pub display_only_reference: bool,
    /// The options the observations' readings
    /// ([`RecordObservation::reading`]) were taken under, `None` where no
    /// observation carries one. A record whose options differ from those of
    /// the readings the value already holds adds rows with nothing measured,
    /// so no column mixes readings taken under different options.
    pub reading_options: Option<crate::reconstruction::ObservationReadingOptions>,
}

impl PointRecord {
    /// Stop stating the patch surface: the height row, the status and every
    /// observation's bits become `None`, so an edit carries the patch's rows
    /// and status into its patch frame by the rule every edit follows. What a
    /// caller that changes the frame of a record it read calls
    /// ([`Self::patch_height_codes_y_x`]).
    pub fn clear_patch_surface(&mut self) {
        self.patch_height_codes_y_x = None;
        self.patch_surface_status = None;
        for observation in &mut self.observations {
            observation.patch_visibility_y_x_bits = None;
        }
    }

    /// Whether this record and `other` say the same thing in every column.
    ///
    /// **Exact on the stored representation**, column for column: the `f64`
    /// coordinate as stored, the `f32` keypoints, the `u8` confidences, the
    /// whole bitmap. Nothing here is approximate, because what this answers is
    /// whether writing this record would leave the point exactly as it is, and
    /// a position that moved by a stored amount is a point that moved.
    ///
    /// The one concession is `NaN`, which is not equal to itself: two `NaN`s in
    /// one column agree here. A free point's constraint distance is `NaN` by
    /// definition, so a structural comparison would report a record as
    /// differing from a copy of itself for no reason other than that neither
    /// constrains anything -- the same reading `constraints_agree` takes of the
    /// column form, held to for every float so that no column can make a record
    /// differ from itself forever.
    pub fn agrees_with(&self, other: &Self) -> bool {
        points_agree(&self.point, &other.point)
            && self.observations.len() == other.observations.len()
            && self
                .observations
                .iter()
                .zip(&other.observations)
                .all(|(a, b)| observations_agree(a, b))
            && halfvecs_agree(self.patch_u_halfvec, other.patch_u_halfvec)
            && halfvecs_agree(self.patch_v_halfvec, other.patch_v_halfvec)
            && self.patch_bitmap == other.patch_bitmap
            && surface_rows_agree(&self.patch_height_codes_y_x, &other.patch_height_codes_y_x)
            && surface_rows_agree(&self.patch_surface_status, &other.patch_surface_status)
            && self.normal_confidence == other.normal_confidence
            && constraint_triples_agree(self.constraint, other.constraint)
            && self.reference_observation == other.reference_observation
    }

    /// This record with its observations sorted by image, ties kept in the
    /// order given, and its reference observation renumbered to follow the
    /// observation it names. A reference that names none of the observations
    /// is kept as it is.
    ///
    /// A stored track is in image order ([`PointSet::tracks`]), so this is the
    /// order a record is stored in.
    pub(crate) fn into_image_order(mut self) -> Self {
        let mut order: Vec<usize> = (0..self.observations.len()).collect();
        order.sort_by_key(|&k| (self.observations[k].image_index, k));
        if order.iter().enumerate().all(|(i, &k)| i == k) {
            return self;
        }
        self.observations = order
            .iter()
            .map(|&k| self.observations[k].clone())
            .collect();
        self.reference_observation = self.reference_observation.map(|r| {
            usize::try_from(r)
                .ok()
                .and_then(|r| order.iter().position(|&k| k == r))
                .map_or(r, |k| k as i32)
        });
        self
    }
}

/// Whether two optional surface rows agree: equal where both are stated. A
/// record that states none says nothing about them, and an edit keeps the
/// point's own ([`PointRecord::patch_height_codes_y_x`]).
fn surface_rows_agree<T: PartialEq>(a: &Option<T>, b: &Option<T>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x == y,
        _ => true,
    }
}

/// Two floats that say the same thing: equal, or both `NaN`.
///
/// `f32` columns are widened to `f64` to be read, which is exact and carries a
/// `NaN` across as one, so one rule covers every float a record holds.
fn floats_agree(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

/// Whether two geometries agree: position, `w`, colour, error and normal.
fn points_agree(a: &Point3D, b: &Point3D) -> bool {
    a.color == b.color
        && floats_agree(a.w, b.w)
        && floats_agree(
            f64::from(a.rms_reprojection_error),
            f64::from(b.rms_reprojection_error),
        )
        && a.position
            .coords
            .iter()
            .zip(b.position.coords.iter())
            .all(|(x, y)| floats_agree(*x, *y))
        && a.normal
            .iter()
            .zip(b.normal.iter())
            .all(|(x, y)| floats_agree(f64::from(*x), f64::from(*y)))
}

/// Whether two observations of a record agree: the image, whatever names the
/// sighting, and its confidence.
fn observations_agree(a: &RecordObservation, b: &RecordObservation) -> bool {
    a.image_index == b.image_index
        && a.feature_index == b.feature_index
        && a.confidence == b.confidence
        && a.reading.unwrap_or(ObservationReading::NOT_MEASURED)
            == b.reading.unwrap_or(ObservationReading::NOT_MEASURED)
        && surface_rows_agree(&a.patch_visibility_y_x_bits, &b.patch_visibility_y_x_bits)
        && match (a.keypoint_xy, b.keypoint_xy) {
            (Some(x), Some(y)) => x
                .iter()
                .zip(&y)
                .all(|(u, v)| floats_agree(f64::from(*u), f64::from(*v))),
            (x, y) => x.is_none() && y.is_none(),
        }
}

/// Whether two half-vector columns agree, both absent included.
fn halfvecs_agree(a: Option<[f32; 3]>, b: Option<[f32; 3]>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x
            .iter()
            .zip(&y)
            .all(|(u, v)| floats_agree(f64::from(*u), f64::from(*v))),
        (x, y) => x.is_none() && y.is_none(),
    }
}

/// Whether two constraint triples say the same thing, `NaN` distances included.
fn constraint_triples_agree(a: Option<(u8, f64, u32)>, b: Option<(u8, f64, u32)>) -> bool {
    match (a, b) {
        (Some((ka, da, ra)), Some((kb, db, rb))) => ka == kb && ra == rb && floats_agree(da, db),
        (x, y) => x.is_none() && y.is_none(),
    }
}

/// A point read through the overlay: a borrow into whichever point set holds
/// it, with the columns addressed by that set's own local index.
///
/// Handing back a view rather than a record is what lets the viewer's Track View
/// and the track rays read an edited reconstruction at the cost of a
/// slice, with no allocation and no materialisation; [`Self::to_record`] is
/// there for the caller that wants the owned form.
#[derive(Clone, Copy)]
pub struct PointView<'a> {
    set: &'a PointSet,
    local: usize,
}

impl PointSet {
    /// Point `p` of this set alone, or `None` past its points.
    /// [`EditedReconstruction::point`] reads a version's point from whichever
    /// set holds it.
    pub fn point_view(&self, p: usize) -> Option<PointView<'_>> {
        (p < self.points.len()).then_some(PointView {
            set: self,
            local: p,
        })
    }
}

impl<'a> PointView<'a> {
    /// The point's geometry.
    pub fn point(&self) -> &'a Point3D {
        &self.set.points[self.local]
    }

    /// The point's whole track, in stored order.
    pub fn observations(&self) -> &'a [TrackObservation] {
        self.set
            .observations_for_point(self.local)
            .expect("a PointView is built only for a point of its set")
    }

    /// The observation rows this point's track occupies in its own set, which
    /// is what every per-observation column here is addressed by.
    fn rows(&self) -> std::ops::Range<usize> {
        self.set.observation_offsets[self.local]..self.set.observation_offsets[self.local + 1]
    }

    /// The `.sift` feature index of each observation, for a `sift_files` base.
    pub fn feature_indexes(&self) -> Option<&'a [u32]> {
        let rows = self.rows();
        self.set.feature_indexes().map(|f| &f[rows])
    }

    /// The photometric-sharpness confidence of each observation, when the
    /// column is carried.
    pub fn observation_confidence(&self) -> Option<&'a [u8]> {
        let rows = self.rows();
        self.set.observation_confidence.as_ref().map(|c| &c[rows])
    }

    /// The readings of each observation on its own render, when the column
    /// is carried ([`PointSet::observation_readings`]).
    pub fn observation_readings(&self) -> Option<&'a [crate::reconstruction::ObservationReading]> {
        let rows = self.rows();
        self.set
            .observation_readings
            .as_ref()
            .map(|r| &r.rows[rows])
    }

    /// The options [`Self::observation_readings`] were taken under.
    pub fn observation_reading_options(
        &self,
    ) -> Option<crate::reconstruction::ObservationReadingOptions> {
        self.set.observation_readings.as_ref().map(|r| r.options)
    }

    /// The sub-pixel `(u, v)` of observation `k` of this track.
    pub fn keypoint_xy(&self, k: usize) -> Option<[f32; 2]> {
        let row = self.set.observation_offsets[self.local] + k;
        let kp = self.set.keypoints_xy()?;
        Some([kp[[row, 0]], kp[[row, 1]]])
    }

    /// The patch frame's `u` half-vector, when the base carries the frame.
    pub fn patch_u_halfvec(&self) -> Option<[f32; 3]> {
        halfvec_row(&self.set.patch_u_halfvec_xyz, self.local)
    }

    /// The patch frame's `v` half-vector, when the base carries the frame.
    pub fn patch_v_halfvec(&self) -> Option<[f32; 3]> {
        halfvec_row(&self.set.patch_v_halfvec_xyz, self.local)
    }

    /// The point's patch frame, when the base carries the frame columns
    /// and this row's half-vectors are non-zero.
    ///
    /// The stored half-vectors are split into a unit axis and a half-size, the
    /// centre is the point's position, and `w` is the **point's** own, since a
    /// bearing's patch is tangent to the direction sphere and the two stored
    /// half-vectors do not say which kind it is.
    pub fn patch_frame(&self) -> Option<OrientedPatch> {
        let (u, hu) = split_halfvec(self.patch_u_halfvec()?);
        let (v, hv) = split_halfvec(self.patch_v_halfvec()?);
        if !(hu > 0.0 && hv > 0.0) {
            return None;
        }
        let point = self.point();
        let mut patch = OrientedPatch::new(point.position, u, v, [hu, hv]);
        patch.w = if point.is_at_infinity() { 0.0 } else { 1.0 };
        Some(patch)
    }

    /// The `(R, R, 4)` patch bitmap, when the base carries the column.
    pub fn patch_bitmap(&self) -> Option<ArrayView3<'a, u8>> {
        self.set
            .patch_bitmaps_y_x_rgba
            .as_ref()
            .map(|b| b.index_axis(Axis(0), self.local))
    }

    /// The `(R, R)` height field of this point's patch surface, when the
    /// base carries the patch surface ([`PointSet::patch_surface`]).
    pub fn patch_height_codes_y_x(&self) -> Option<ndarray::ArrayView2<'a, i8>> {
        self.set
            .patch_surface
            .as_deref()
            .map(|s| s.height_codes_y_x.index_axis(Axis(0), self.local))
    }

    /// The status of this point's patch surface, when the base carries the
    /// patch surface.
    pub fn patch_surface_status(&self) -> Option<PatchSurfaceStatus> {
        self.set
            .patch_surface
            .as_deref()
            .and_then(|s| s.status_of(self.local))
    }

    /// The packed visibility bits of observation `k` of this track, when the
    /// base carries the patch surface.
    pub fn patch_visibility_y_x_bits(&self, k: usize) -> Option<ndarray::ArrayView1<'a, u8>> {
        let row = self.set.observation_offsets[self.local] + k;
        self.set
            .patch_surface
            .as_deref()
            .map(|s| s.visibility_y_x_bits.index_axis(Axis(0), row))
    }

    /// The point set this point is a row of, and its row there.
    pub(crate) fn point_set_row(&self) -> (&'a PointSet, usize) {
        (self.set, self.local)
    }

    /// This point's patch frame as stored, when the base carries the frame.
    pub(crate) fn stored_patch_frame(&self) -> Option<StoredPatchFrame> {
        self.set.stored_patch_frame(self.local)
    }

    /// The confidence in this point's normal, when the column is carried.
    pub fn normal_confidence(&self) -> Option<u8> {
        self.set.normal_confidence.as_ref().map(|c| c[self.local])
    }

    /// This point's view-direction coefficients, or `None` where its term is
    /// not fitted ([`PointSet::view_direction_term`]). A [`PointRecord`] does
    /// not state them: they follow the point's frame.
    pub fn view_direction_term(&self) -> Option<[f32; 3]> {
        self.set.view_direction_term(self.local)
    }

    /// Whether the colour model's calibration can fit this point a
    /// view-direction term ([`PointSet::can_have_view_direction_term`]).
    pub fn can_have_view_direction_term(&self) -> bool {
        self.set.can_have_view_direction_term(self.local)
    }

    /// Whether a constraint holds this point or ranges it, so that no
    /// calibration fits it a view-direction term.
    pub fn is_held_or_ranged(&self) -> bool {
        self.set.is_held_or_ranged(self.local)
    }

    /// The constraint triple, when the columns are carried.
    pub fn constraint(&self) -> Option<(u8, f64, u32)> {
        self.set.point_constraints.as_ref().map(|c| {
            (
                c.point_constraints[self.local],
                c.constraint_distances[self.local],
                c.constraint_reference_images[self.local],
            )
        })
    }

    /// The index, among [`Self::observations`], of the observation the patch
    /// bitmap is, or is to be, rendered from, `-1` for no reference chosen,
    /// when the base carries the column.
    pub fn reference_observation(&self) -> Option<i32> {
        self.set
            .reference_observations
            .as_ref()
            .map(|r| r[self.local])
    }

    /// Whether this point's reference is a pick only the display render made
    /// ([`PointSet::display_only_references`]), which a save writes as `-1`.
    pub fn display_only_reference(&self) -> bool {
        self.set
            .display_only_references
            .as_ref()
            .is_some_and(|m| m[self.local])
    }

    /// The owned form of everything above.
    pub fn to_record(&self) -> PointRecord {
        let observations = self
            .observations()
            .iter()
            .enumerate()
            .map(|(k, obs)| RecordObservation {
                image_index: obs.image_index,
                feature_index: self.feature_indexes().map(|f| f[k]),
                keypoint_xy: self.keypoint_xy(k),
                confidence: self.observation_confidence().map(|c| c[k]),
                reading: self.observation_readings().map(|r| r[k]),
                patch_visibility_y_x_bits: self.patch_visibility_y_x_bits(k).map(|b| b.to_vec()),
            })
            .collect();
        PointRecord {
            point: self.point().clone(),
            observations,
            patch_u_halfvec: self.patch_u_halfvec(),
            patch_v_halfvec: self.patch_v_halfvec(),
            patch_bitmap: self.patch_bitmap().map(|b| b.to_owned()),
            patch_height_codes_y_x: self.patch_height_codes_y_x().map(|h| h.to_owned()),
            patch_surface_status: self.patch_surface_status(),
            normal_confidence: self.normal_confidence(),
            constraint: self.constraint(),
            reference_observation: self.reference_observation(),
            display_only_reference: self.display_only_reference(),
            reading_options: self.set.observation_readings.as_ref().map(|r| r.options),
        }
    }
}

/// Row `i` of an optional `(P, 3)` half-vector column.
fn halfvec_row(arr: &Option<Array2<f32>>, i: usize) -> Option<[f32; 3]> {
    arr.as_ref().map(|a| [a[[i, 0]], a[[i, 1]], a[[i, 2]]])
}

/// A reconstruction value that is a shared base plus what this version changed.
///
/// The base is never written. A point edit deletes an index of the base and, if
/// the point survives the edit, re-adds its whole record to `added`, so the
/// cost of an edit is the size of the records it touches and every version in a
/// run of edits shares one base. Indexes are stable for the base's lifetime:
/// a base point keeps its index, a deleted index resolves to nothing and is
/// never reused, and an addition takes the next index at or after the base's
/// point count. [`Self::materialize`] is the one operation that renumbers.
///
/// The two things besides points an overlay holds are the measurements
/// ([`Self::with_measurements`]) and the annotations
/// ([`Self::with_annotations`]): a version whose measurements or annotations
/// differ from its base's carries its own, so an edit of either shares the
/// whole base rather than copying the point columns into a new one.
///
/// Equality is over the base's *contents* and the edits, so two values built
/// from equal bases with equal edits are equal even when the bases are separate
/// allocations. It compares the point side, the measurements and the
/// annotations, which is what an overlay edit can change, and it reads two
/// `NaN` constraint distances as agreeing, since both say the point is at no
/// distance from anything.
pub struct EditedReconstruction {
    /// What was loaded, or the last materialisation. Shared by every version in
    /// a run of point edits.
    pub base: Arc<SfmrReconstruction>,
    /// The edited indexes that are gone. Below `base.point_count()` these are
    /// base indexes; at or above it they are additions this overlay has since
    /// deleted or replaced, whose rows stay in `added` so that the indexes
    /// after them do not move.
    pub deleted_points: HashSet<u32>,
    /// The points this version holds and the base does not, as a point set with
    /// exactly the base's columns, whose observations index the base's image
    /// set.
    pub added: PointSet,
    /// For each added point, the base index it replaces (a modified point), or
    /// `None` for a point that is new. What puts a modified point back in its
    /// place at materialisation.
    pub replaces: Vec<Option<u32>>,
    /// The measurements this version holds in place of the base's, or `None`
    /// where it holds the base's own. Read them through
    /// [`Self::measurements`]; set them with [`Self::with_measurements`].
    measurements: Option<Arc<MeasurementsData>>,
    /// The annotations this version holds in place of the base's, or `None`
    /// where it holds the base's own. Read them through
    /// [`Self::annotations`]; set them with [`Self::with_annotations`].
    annotations: Option<Arc<AnnotationsData>>,
    /// The base's content hashes, computed on first request. Not part of the
    /// value: two equal values agree on it whether or not either has asked.
    base_hash: OnceLock<ContentHash>,
    /// What the point-or-bearing test reads off the base, measured on first
    /// request and shared by every version cloned from this one, since they
    /// share the base. Not part of the value, for the reason `base_hash` is
    /// not.
    base_measures: Arc<BaseMeasures>,
}

/// What [`EditedReconstruction::base_colour_test`] answers.
#[derive(Debug, Clone)]
pub(crate) enum BaseColourTest {
    /// The base's colour test.
    Read(Arc<ColourTest>),
    /// No colour test can be read from the base.
    NotAvailable,
    /// The base has no test kept, and the views given lack the photograph
    /// of an image some point of the base observes, so none can be read.
    PhotographsMissing,
}

/// Why [`EditedReconstruction::base_colour_test`] gave no answer.
#[derive(Debug)]
pub(crate) enum BaseColourTestError {
    /// Fewer views were given than the base has images.
    ViewsMissing {
        /// How many were given.
        got: usize,
        /// How many images the base has.
        expected: usize,
    },
    /// The call was cancelled.
    Cancelled,
    /// A read of a photograph failed.
    Photograph(PhotographReadError),
}

/// Whether `view`'s source is a photograph of the size its camera says. A
/// source of another size is not that camera's photograph: clearing
/// inconsistent colour leaves such a photograph out for the same reason, and
/// the one-pixel placeholder a caller puts in the place of an image it did
/// not decode is one.
fn is_camera_sized(view: &ProjectedImage<'_>) -> bool {
    view.source.layout().level_size(0) == (view.camera.width, view.camera.height)
}

/// The base's measured noise level and minimum point depth, each computed
/// once. See [`EditedReconstruction::base_reprojection_noise_px`].
#[derive(Default)]
struct BaseMeasures {
    /// `reprojection_noise_px`, or why there is none, as a sentence, kept
    /// only once a measurement completed.
    noise_px: OnceLock<Result<f64, String>>,
    /// `median_noise_px`, kept only once a measurement completed.
    median_noise_px: OnceLock<Option<f64>>,
    /// `min_point_depth`.
    min_point_depth: OnceLock<f64>,
    /// The colour test read from the base, or `None` where none can be read
    /// from it. See [`EditedReconstruction::base_colour_test`].
    colour_test: OnceLock<Option<Arc<ColourTest>>>,
}

impl Clone for EditedReconstruction {
    fn clone(&self) -> Self {
        Self {
            base: Arc::clone(&self.base),
            deleted_points: self.deleted_points.clone(),
            added: self.added.clone(),
            replaces: self.replaces.clone(),
            measurements: self.measurements.clone(),
            annotations: self.annotations.clone(),
            base_hash: self.base_hash.clone(),
            base_measures: Arc::clone(&self.base_measures),
        }
    }
}

impl std::fmt::Debug for EditedReconstruction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EditedReconstruction")
            .field("base_point_count", &self.base.point_count())
            .field("deleted", &self.deleted_points.len())
            .field("added", &self.added.point_count())
            .field("own_measurements", &self.measurements.is_some())
            .field("own_annotations", &self.annotations.is_some())
            .finish()
    }
}

impl PartialEq for EditedReconstruction {
    fn eq(&self, other: &Self) -> bool {
        // The overlay first: it is the small half, and it is what differs
        // between two versions of the same base.
        self.deleted_points == other.deleted_points
            && self.replaces == other.replaces
            && point_sets_equal(&self.added, &other.added)
            && self.measurements() == other.measurements()
            && self.annotations() == other.annotations()
            && (Arc::ptr_eq(&self.base, &other.base)
                || point_sets_equal(&self.base.point_set, &other.base.point_set))
    }
}

/// Whether two point sets hold the same points, tracks and columns. The derived
/// indexes are a function of those, so they are not compared.
fn point_sets_equal(a: &PointSet, b: &PointSet) -> bool {
    a.points == b.points
        && a.observation_counts == b.observation_counts
        && a.tracks == b.tracks
        && a.feature_indexes() == b.feature_indexes()
        && a.keypoints_xy() == b.keypoints_xy()
        && a.observation_confidence == b.observation_confidence
        && a.observation_readings == b.observation_readings
        && a.patch_u_halfvec_xyz == b.patch_u_halfvec_xyz
        && a.patch_v_halfvec_xyz == b.patch_v_halfvec_xyz
        && a.patch_bitmaps_y_x_rgba.as_deref() == b.patch_bitmaps_y_x_rgba.as_deref()
        && a.normal_confidence == b.normal_confidence
        && constraints_agree(&a.point_constraints, &b.point_constraints)
        && a.reference_observations == b.reference_observations
        && a.display_only_references == b.display_only_references
        && a.patch_surface.as_deref() == b.patch_surface.as_deref()
        && a.view_direction_terms == b.view_direction_terms
}

/// Whether two constraint columns say the same thing.
///
/// A free point's distance is `NaN`, which is not equal to itself, so a
/// structural comparison would report two identical reconstructions as
/// different for no reason other than that neither constrains anything. Two
/// `NaN` distances say the same thing -- no distance -- so here they agree.
fn constraints_agree(
    a: &Option<PointConstraintColumns>,
    b: &Option<PointConstraintColumns>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.point_constraints == b.point_constraints
                && a.constraint_reference_images == b.constraint_reference_images
                && a.constraint_distances.len() == b.constraint_distances.len()
                && a.constraint_distances
                    .iter()
                    .zip(&b.constraint_distances)
                    .all(|(x, y)| floats_agree(*x, *y))
        }
        _ => false,
    }
}

/// `recon`'s reprojection noise level, in px, or a sentence saying why it has
/// none: the measure [`EditedReconstruction::base_reprojection_noise_px`] keeps
/// for a base, taken on a plain value by a caller that has no
/// `EditedReconstruction` to keep it in. Measured through `progress`, as
/// [`SfmrReconstruction::reprojection_noise`] is.
///
/// # Errors
///
/// [`Cancelled`] where `progress` was cancelled, which is no answer about the
/// noise level, so it is not one of the sentences.
pub(crate) fn reprojection_noise_level(
    recon: &SfmrReconstruction,
    progress: &Progress<'_>,
) -> Result<Result<f64, String>, Cancelled> {
    Ok(match recon.reprojection_noise_px(progress) {
        Ok(Some(s)) if s.is_finite() => Ok(s),
        Ok(Some(s)) => Err(format!(
            "the reconstruction's reprojection noise measures {s} px"
        )),
        Ok(None) => Err(
            "the reconstruction has no observation of a finite point to \
                         measure the reprojection noise from"
                .to_string(),
        ),
        Err(ReconstructionError::Cancelled) => return Err(Cancelled),
        Err(e) => Err(format!("the reprojection noise could not be measured: {e}")),
    })
}

impl EditedReconstruction {
    /// A version that is exactly its base: nothing deleted, nothing added.
    pub fn new(base: Arc<SfmrReconstruction>) -> Self {
        let added = empty_like(&base.point_set, base.image_count());
        Self {
            base,
            deleted_points: HashSet::new(),
            added,
            replaces: Vec::new(),
            measurements: None,
            annotations: None,
            base_hash: OnceLock::new(),
            base_measures: Arc::default(),
        }
    }

    /// The measurements this version holds: its own where an edit set them
    /// ([`Self::with_measurements`]), and otherwise the base's.
    pub fn measurements(&self) -> &MeasurementsData {
        self.measurements
            .as_deref()
            .unwrap_or(&self.base.image_set.measurements)
    }

    /// This version with `measurements` in place of the ones it holds, and
    /// nothing else changed.
    ///
    /// The result shares the base (the same [`Arc`]) and carries the point
    /// overlay across as it is, since a measurement names images and pixels
    /// and no point index. So a measurement edit costs the measurements and
    /// nothing of the points, the tracks or the patch bitmaps, and every point
    /// index means in the result what it meant here. [`Self::materialize`]
    /// writes them into the plain value, which is how they reach a save.
    ///
    /// They are not checked against the image set here: the caller builds
    /// them from rows it has checked, as
    /// [`commit_measurement`](crate::bench::commit_measurement) does.
    pub fn with_measurements(&self, measurements: MeasurementsData) -> Self {
        let mut next = self.clone();
        next.measurements = Some(Arc::new(measurements));
        next
    }

    /// The annotations this version holds: its own where an edit set them
    /// ([`Self::with_annotations`]), and otherwise the base's.
    pub fn annotations(&self) -> &AnnotationsData {
        self.annotations
            .as_deref()
            .unwrap_or(&self.base.image_set.annotations)
    }

    /// This version with `annotations` in place of the ones it holds, and
    /// nothing else changed.
    ///
    /// The result shares the base (the same [`Arc`]) and carries the point
    /// overlay and the measurements across as they are, since an annotation
    /// names images and pixels and no point index. [`Self::materialize`]
    /// writes them into the plain value, which is how they reach a save.
    ///
    /// They are not checked against the image set here: the caller builds
    /// them from rows it has checked, as
    /// [`commit_annotation`](crate::bench::commit_annotation) does.
    pub fn with_annotations(&self, annotations: AnnotationsData) -> Self {
        let mut next = self.clone();
        next.annotations = Some(Arc::new(annotations));
        next
    }

    /// Whether this version differs from its base: a point deleted, added or
    /// replaced, or measurements or annotations of its own
    /// ([`Self::with_measurements`], [`Self::with_annotations`]).
    ///
    /// A value for which this is false is exactly its base, so a caller that
    /// wants the plain reconstruction can read the base instead of
    /// materialising.
    pub fn has_edits(&self) -> bool {
        !self.deleted_points.is_empty()
            || !self.added.points.is_empty()
            || self.measurements.is_some()
            || self.annotations.is_some()
    }

    /// The base's reprojection noise level, in px: its
    /// [`reprojection_noise_px`](SfmrReconstruction::reprojection_noise_px),
    /// measured through `progress` on the first call that completes and kept
    /// for every later call on a version that shares this base, which reads
    /// no progress.
    ///
    /// The noise level the bench weights a track's rays by in the
    /// point-or-bearing test. It is the base's and not this version's because a
    /// version differs from its base by a handful of edited points, while the
    /// measure is over every observation of every finite point; and the base is
    /// what a run of edits shares, so the measure is taken once per base rather
    /// than once per edit. A new base (a load, a materialisation, a whole-value
    /// edit) starts with none.
    ///
    /// A base whose keypoints sit at the exact projections of its points
    /// measures the resolution an `f32` keypoint is stored at
    /// ([`keypoint_resolution_px`](crate::analysis::reprojection_noise::keypoint_resolution_px)).
    ///
    /// # Errors
    ///
    /// The inner `Err` is a sentence saying why there is no level: no
    /// observation of a finite point to measure it from, or pixels that could
    /// not be read (a `sift_files` base without its `.sift` files). It is kept
    /// too, so a base without a level does not re-read its `.sift` files on
    /// every call. The outer [`Cancelled`] is a call whose `progress` was
    /// cancelled; it keeps nothing, so the next call measures again.
    pub fn base_reprojection_noise_px(
        &self,
        progress: &Progress<'_>,
    ) -> Result<Result<f64, String>, Cancelled> {
        let kept = &self.base_measures.noise_px;
        if let Some(level) = kept.get() {
            return Ok(level.clone());
        }
        let level = reprojection_noise_level(&self.base, progress)?;
        // Another thread may have kept one meanwhile; both measured the same
        // base, so either answer is the one kept.
        Ok(kept.get_or_init(|| level).clone())
    }

    /// Whether [`Self::base_reprojection_noise_px`] would measure: no level,
    /// or reason for none, is kept for the base yet.
    pub(crate) fn base_reprojection_noise_is_unmeasured(&self) -> bool {
        self.base_measures.noise_px.get().is_none()
    }

    /// The base's median noise, in px: its
    /// [`median_noise_px`](SfmrReconstruction::median_noise_px), the capture's
    /// σ the adjustment in passes reads, `None` where no observation has a
    /// valid residual. It is the base's rather than this version's for the
    /// reason [`Self::base_reprojection_noise_px`] is.
    ///
    /// Measured through `progress` on the first call that completes, and kept
    /// for every later call on a version that shares this base, which reads
    /// no progress. A call that is cancelled or fails keeps nothing, so the
    /// next call measures again.
    ///
    /// The noise level the viewer's consensus retriangulation states its
    /// default pixel bound in.
    ///
    /// # Errors
    ///
    /// [`median_noise_px`](SfmrReconstruction::median_noise_px)'s:
    /// [`ReconstructionError::Cancelled`] where `progress` was cancelled, and
    /// [`ReconstructionError::SiftRead`] where pixels could not be read.
    pub fn base_median_noise_px(
        &self,
        progress: &Progress<'_>,
    ) -> Result<Option<f64>, ReconstructionError> {
        let kept = &self.base_measures.median_noise_px;
        if let Some(sigma) = kept.get() {
            return Ok(*sigma);
        }
        let sigma = self.base.median_noise_px(progress)?;
        // Another thread may have kept one meanwhile; both measured the same
        // base, so either answer is the one kept.
        Ok(*kept.get_or_init(|| sigma))
    }

    /// The base's [`min_point_depth`](SfmrReconstruction::min_point_depth),
    /// computed on the first call and kept as
    /// [`Self::base_reprojection_noise_px`] is.
    pub fn base_min_point_depth(&self) -> f64 {
        *self
            .base_measures
            .min_point_depth
            .get_or_init(|| self.base.min_point_depth())
    }

    /// Whether [`Self::base_colour_test`] would read the photographs, given
    /// every image's: the base's colour test has not been read yet and can
    /// be, and the base's colour model stores none read at the default
    /// options.
    pub(crate) fn base_colour_test_is_unread(&self) -> bool {
        self.base_measures.colour_test.get().is_none()
            && can_clear_inconsistent_colour(&self.base).is_ok()
            && ColourTest::of_stored(&self.base, &ClearInconsistentColourOptions::default())
                .is_none()
    }

    /// The colour test of the base: the expected error, the bar and the
    /// minimum region clearing inconsistent colour judges by at its default
    /// options. It is the test the base's colour model stores where its
    /// calibration stored one at those options and the base's patch
    /// resolution, and otherwise the test read from the base on the first
    /// call that is given the photograph of every image a point of the base
    /// observes. Either is kept for every version that shares this base.
    ///
    /// `images` holds a view per image of the base, in image order; views
    /// past the base's images are not read. The answer is one of three:
    ///
    /// - [`BaseColourTest::Read`], the test, kept on the base, stored in its
    ///   colour model, or read by this call. A call that finds a test kept
    ///   or stored reads no view, so its `images` need hold no photograph.
    /// - [`BaseColourTest::NotAvailable`] where none can be read from the
    ///   base: its colour model calibrates no image, it has no inline
    ///   keypoints, or its patch frames or colour records cannot be read.
    ///   That is a property of the base and is kept too.
    /// - [`BaseColourTest::PhotographsMissing`] where no test is kept or
    ///   stored and `images` lacks the photograph of an image some point of
    ///   the base observes. A view whose source is not the size its camera
    ///   says is no photograph of its image, as the one-pixel placeholder is
    ///   not that a
    ///   caller puts in the place of an image it did not decode; clearing
    ///   inconsistent colour leaves such a photograph out, and so does this.
    ///   The test is read from every view of every point, so one read with
    ///   an observed image left out would be another test than the base's;
    ///   none is read and nothing is kept, and a later call with those
    ///   photographs reads it. An image no point observes has no view to
    ///   read, and needs no photograph.
    ///
    /// The test is the base's and not this version's for the reasons
    /// [`Self::base_reprojection_noise_px`] is: the bar is a far quantile
    /// over the near-identical view pairs of every point, which a handful of
    /// edited points does not move, and the base is what a run of edits
    /// shares, so the photographs are read for it once per base and not once
    /// per edit.
    ///
    /// `progress` receives the phases `read noise floors` and `read null
    /// views` on the call that reads the test. Two calls that find no test
    /// at the same time both read it, and both read the same one.
    ///
    /// # Errors
    ///
    /// [`BaseColourTestError::ViewsMissing`] where `images` holds fewer views
    /// than the base has images, [`BaseColourTestError::Cancelled`] where
    /// `progress` was cancelled, and [`BaseColourTestError::Photograph`] for
    /// a photograph read that failed. None is kept: the next call starts
    /// again.
    pub(crate) fn base_colour_test(
        &self,
        images: &[ProjectedImage<'_>],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<BaseColourTest, BaseColourTestError> {
        let expected = self.base.image_count();
        if images.len() < expected {
            return Err(BaseColourTestError::ViewsMissing {
                got: images.len(),
                expected,
            });
        }
        let answer = |kept: &Option<Arc<ColourTest>>| match kept {
            Some(test) => BaseColourTest::Read(Arc::clone(test)),
            None => BaseColourTest::NotAvailable,
        };
        let kept = &self.base_measures.colour_test;
        if let Some(test) = kept.get() {
            return Ok(answer(test));
        }
        if can_clear_inconsistent_colour(&self.base).is_err() {
            return Ok(answer(kept.get_or_init(|| None)));
        }
        // The test the base's colour model stores needs no photograph.
        let options = ClearInconsistentColourOptions::default();
        if let Some(test) = ColourTest::of_stored(&self.base, &options) {
            return Ok(answer(kept.get_or_init(|| Some(Arc::new(test)))));
        }
        // A view that is no photograph of its image is left out, and the
        // test is read only where no point observes an image left out.
        let views: Vec<Option<ProjectedImage<'_>>> = images[..expected]
            .iter()
            .map(|view| is_camera_sized(view).then_some(*view))
            .collect();
        let observed_without_photograph = views.iter().any(Option::is_none)
            && (self.base.point_set.tracks.iter()).any(|t| {
                views
                    .get(t.image_index as usize)
                    .is_some_and(Option::is_none)
            });
        if observed_without_photograph {
            return Ok(BaseColourTest::PhotographsMissing);
        }
        let test =
            match ColourTest::of_reconstruction(&self.base, &views, None, pool, &options, progress)
            {
                Ok(test) => Some(Arc::new(test)),
                Err(ClearInconsistentColourError::Cancelled) => {
                    return Err(BaseColourTestError::Cancelled)
                }
                Err(ClearInconsistentColourError::Photograph(e)) => {
                    return Err(BaseColourTestError::Photograph(e))
                }
                // What is left is the base's: patch frames or colour records
                // that cannot be read.
                Err(_) => None,
            };
        Ok(answer(kept.get_or_init(|| test)))
    }

    /// How many points this version holds: the base's, less the deletions, plus
    /// the live additions. O(1).
    pub fn point_count(&self) -> usize {
        self.base.point_count() + self.added.point_count() - self.deleted_points.len()
    }

    /// How many of this version's points are at infinity: the base's, plus the
    /// additions at infinity, less the deleted or replaced points at infinity,
    /// whether a deleted index is a base row or an addition. A replacement that
    /// turns a position into a bearing, or a bearing into a position, is
    /// counted by its new record. Linear in the additions and the deletions,
    /// which are the number of hand edits a version stands on.
    pub fn infinity_point_count(&self) -> usize {
        let base_count = self.base.point_count();
        let added_at_infinity = self
            .added
            .points
            .iter()
            .filter(|p| p.is_at_infinity())
            .count();
        let deleted_at_infinity = self
            .deleted_points
            .iter()
            .filter(|&&index| {
                let i = index as usize;
                let point = if i < base_count {
                    self.base.point_set.points.get(i)
                } else {
                    self.added.points.get(i - base_count)
                };
                point.is_some_and(|p| p.is_at_infinity())
            })
            .count();
        self.base.point_set.infinity_point_count + added_at_infinity - deleted_at_infinity
    }

    /// How many observations this version holds: the base's and the additions',
    /// less every observation of a point the version has deleted.
    ///
    /// The count a version reports rather than the base's `tracks.len()`: a
    /// point edit adds and removes whole tracks, so a reader that asks the base
    /// is told what the file held before the session started. Linear in the
    /// deleted set, which is the number of hand edits a version stands on
    /// rather than anything that scales with the scene.
    pub fn observation_count(&self) -> usize {
        let base_count = self.base.point_count();
        let live = self.base.point_set.tracks.len() + self.added.tracks.len();
        live - self
            .deleted_points
            .iter()
            .map(|&index| {
                let i = index as usize;
                let (set, local) = if i < base_count {
                    (&self.base.point_set, i)
                } else {
                    (&self.added, i - base_count)
                };
                set.observations_for_point(local)
                    .expect("a deleted point is a point of the base or of the additions")
                    .len()
            })
            .sum::<usize>()
    }

    /// How many images: the base's, always. An image edit is not an overlay
    /// edit.
    pub fn image_count(&self) -> usize {
        self.base.image_count()
    }

    /// How many points the base holds, which is where the addition indexes
    /// start.
    pub fn base_point_count(&self) -> usize {
        self.base.point_count()
    }

    /// One past the largest index this version has ever handed out. Every live
    /// point's index is below it, and no index below it is ever reused.
    pub fn index_bound(&self) -> u32 {
        (self.base.point_count() + self.added.point_count()) as u32
    }

    /// Whether `index` named a point that has since been deleted or replaced.
    pub fn is_deleted(&self, index: u32) -> bool {
        self.deleted_points.contains(&index)
    }

    /// Where the point a *base row* holds lives in this version, or `None` when
    /// the version deleted it outright.
    ///
    /// The base index itself when no edit has touched the point, and the
    /// addition that superseded it when one replaced it. `replace_point`
    /// carries the base index a record descends from forward through a chain,
    /// so a point modified twice still answers here, and the deleted set picks
    /// the one link of that chain which is live.
    ///
    /// The accessor for a caller holding an index *into the base* rather than
    /// into the version. `PointSet::image_feature_to_point` is the one in the
    /// viewer: it is built once per base and says nothing about what the
    /// versions above it did, so reading it without this turns a deleted point
    /// into a feature that still draws and still selects.
    ///
    /// Linear in the addition count, which is the number of hand edits a
    /// version stands on rather than anything that scales with the scene.
    pub fn live_index_of_base(&self, base_index: u32) -> Option<u32> {
        let base_count = self.base.point_count() as u32;
        if base_index >= base_count {
            return None;
        }
        if !self.deleted_points.contains(&base_index) {
            return Some(base_index);
        }
        self.replaces
            .iter()
            .enumerate()
            .map(|(a, replaced)| (base_count + a as u32, replaced))
            .find(|(index, replaced)| {
                **replaced == Some(base_index) && !self.deleted_points.contains(index)
            })
            .map(|(index, _)| index)
    }

    /// The point at `index`, or `None` when that index names no live point.
    ///
    /// Below the base's point count the index is a base index; at or above it,
    /// an addition. The caller does not learn which, which is the point: the
    /// panel, the picker and the ray builder read one accessor and never
    /// materialise.
    pub fn point(&self, index: u32) -> Option<PointView<'_>> {
        if self.deleted_points.contains(&index) {
            return None;
        }
        let base_count = self.base.point_count();
        let i = index as usize;
        if i < base_count {
            self.base.point_set.point_view(i)
        } else {
            self.added.point_view(i - base_count)
        }
    }

    /// The images that observe the point at `index`, in stored order, or an
    /// empty list when the index names no live point.
    ///
    /// The overlay's answer to `SfmrReconstruction::track_image_indices`, which
    /// reads the base and so cannot see an addition's track.
    pub fn track_image_indices(&self, index: u32) -> Vec<usize> {
        self.point(index).map_or_else(Vec::new, |view| {
            view.observations()
                .iter()
                .map(|o| o.image_index as usize)
                .collect()
        })
    }

    /// The affine shape of one observation's keypoint, read through the
    /// overlay.
    ///
    /// The overlay's answer to `SfmrReconstruction::observation_affine_shape`:
    /// the same projection algebra, over the frame and position this version
    /// holds for the point rather than the base's.
    pub fn observation_affine_shape(
        &self,
        index: u32,
        image_index: usize,
        keypoint_xy: [f32; 2],
    ) -> Option<[[f32; 2]; 2]> {
        let view = self.point(index)?;
        let u = view.patch_u_halfvec()?;
        let v = view.patch_v_halfvec()?;
        super::data::patch_affine_shape(
            view.point(),
            nalgebra::Vector3::new(u[0] as f64, u[1] as f64, u[2] as f64),
            nalgebra::Vector3::new(v[0] as f64, v[1] as f64, v[2] as f64),
            &self.base.image_set,
            image_index,
            keypoint_xy,
        )
    }

    /// Every live index, ascending. Base points first, then additions in the
    /// order they were made -- which is materialisation's order for the
    /// appended points and not for the modified ones.
    pub fn live_indexes(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.index_bound()).filter(|i| !self.deleted_points.contains(i))
    }

    // ── Column presence, answered from the base ──────────────────────

    /// The `feature_source` discriminator, the base's.
    pub fn feature_source(&self) -> &str {
        self.base.feature_source()
    }

    /// Whether observations carry `.sift` feature indexes.
    pub fn has_feature_indexes(&self) -> bool {
        self.base.feature_indexes().is_some()
    }

    /// Whether observations carry inline keypoints.
    pub fn has_keypoints(&self) -> bool {
        self.base.keypoints_xy().is_some()
    }

    /// Whether observations carry a confidence.
    pub fn has_observation_confidence(&self) -> bool {
        self.base.point_set.observation_confidence.is_some()
    }

    /// Whether observations carry their readings
    /// ([`PointSet::observation_readings`]).
    pub fn has_observation_readings(&self) -> bool {
        self.base.point_set.observation_readings.is_some()
    }

    /// The options this version's readings stand under: the base's where it
    /// carries readings, else those of the first record that brought readings
    /// to it, `None` where neither has any. A record whose readings stand
    /// under other options adds rows with nothing measured.
    pub fn observation_reading_options(
        &self,
    ) -> Option<crate::reconstruction::ObservationReadingOptions> {
        self.base
            .point_set
            .observation_readings
            .as_ref()
            .or(self.added.observation_readings.as_ref())
            .map(|r| r.options)
    }

    /// Whether points carry a patch frame.
    pub fn has_patch_frames(&self) -> bool {
        self.base.point_set.patch_u_halfvec_xyz.is_some()
    }

    /// Whether points carry a patch bitmap.
    pub fn has_patch_bitmaps(&self) -> bool {
        self.base.point_set.patch_bitmaps_y_x_rgba.is_some()
    }

    /// Whether points carry a patch surface ([`PointSet::patch_surface`]).
    pub fn has_patch_surface(&self) -> bool {
        self.base.point_set.patch_surface.is_some()
    }

    /// Whether points carry a normal confidence.
    pub fn has_normal_confidence(&self) -> bool {
        self.base.point_set.normal_confidence.is_some()
    }

    /// Whether points carry view-direction terms
    /// ([`PointSet::view_direction_terms`]).
    pub fn has_view_direction_terms(&self) -> bool {
        self.base.point_set.view_direction_terms.is_some()
    }

    /// Whether points carry the constraint triple.
    pub fn has_point_constraints(&self) -> bool {
        self.base.point_set.point_constraints.is_some()
    }

    /// Whether points carry a reference observation, which they do exactly
    /// when they carry a patch frame.
    pub fn has_reference_observations(&self) -> bool {
        self.base.point_set.reference_observations.is_some()
    }

    /// How many camera models the **posed** images of this value are taken
    /// through, which is zero when none of them carries a pose.
    ///
    /// Zero means nothing is posed. The viewer's menu gates for the bundle
    /// adjustment, the retriangulation and the covered-observation prune ask
    /// that question here, and so does `prune_covered_observations` before it
    /// starts, so for the prune the sentence its menu entry is greyed with and
    /// the refusal the operation produces are read off one count. An unposed
    /// image states no ray, so its lens is not counted.
    pub fn posed_lens_count(&self) -> usize {
        self.posed_lenses().len()
    }

    /// The shared camera indexes the **posed** images of this value are taken
    /// through, ascending and each once: the cameras a bundle adjustment
    /// solves, and so the ones a caller offering its focal release checks.
    pub fn posed_lenses(&self) -> Vec<u32> {
        let mut lenses: Vec<u32> = self
            .base
            .image_set
            .images
            .iter()
            .filter(|image| image.is_posed())
            .map(|image| image.camera_index)
            .collect();
        lenses.sort_unstable();
        lenses.dedup();
        lenses
    }

    // ── The point edits ──────────────────────────────────────────────

    /// Delete the point at `index`.
    ///
    /// The base is untouched: the index joins the deleted set, and every other
    /// index keeps resolving to the record it resolved to before.
    pub fn delete_point(&mut self, index: u32) -> Result<(), EditError> {
        if self.point(index).is_none() {
            return Err(EditError::NoSuchPoint(index));
        }
        self.deleted_points.insert(index);
        Ok(())
    }

    /// Delete every point in `indices`, or none of them.
    ///
    /// Every index is checked before any is deleted, so a refusal leaves the
    /// value as it was. Duplicates are allowed and count once, and an empty
    /// list changes nothing. This is the many-point form of
    /// [`Self::delete_point`].
    pub fn delete_points(&mut self, indices: &[u32]) -> Result<(), EditError> {
        if let Some(&bad) = indices.iter().find(|&&i| self.point(i).is_none()) {
            return Err(EditError::NoSuchPoint(bad));
        }
        self.deleted_points.extend(indices.iter().copied());
        Ok(())
    }

    /// Replace the point at `index` with `record`, and give back the index the
    /// replacement took.
    ///
    /// This is delete-and-re-add: whatever changed about the point -- its
    /// position, its constraint, its frame, its track -- the old index is
    /// deleted and the whole new record is appended. The base index the point
    /// occupies is recorded against the replacement, so materialisation puts it
    /// back in its place; replacing a point that is itself a replacement keeps
    /// the original base index rather than chaining.
    ///
    /// The record's observations are stored in image order, the reference
    /// observation following the observation it names, as a stored track is.
    ///
    /// Where the base carries the patch surface, the record's rows and status
    /// are stored as stated or refused ([`PointRecord::patch_surface_status`]);
    /// rows it does not state are carried from the replaced point by the rule
    /// every edit follows. So is the point's view-direction term, which a
    /// record does not state ([`carry_view_direction_term`], with
    /// [`PatchFrameEdit::Compared`]).
    pub fn replace_point(&mut self, index: u32, record: PointRecord) -> Result<u32, EditError> {
        self.replace_point_by(index, record, Some(PatchFrameEdit::Compared))
    }

    /// [`Self::replace_point`] for a caller that says how the record's patch
    /// frame came from the replaced point's, for its view-direction term:
    /// `None` where the record is not that point's patch alone, as a merge of
    /// several points is, and the term is then not fitted.
    pub(crate) fn replace_point_by(
        &mut self,
        index: u32,
        record: PointRecord,
        edit: Option<PatchFrameEdit>,
    ) -> Result<u32, EditError> {
        let base_count = self.base.point_count() as u32;
        if self.point(index).is_none() {
            return Err(EditError::NoSuchPoint(index));
        }
        let replaces = if index < base_count {
            Some(index)
        } else {
            self.replaces[(index - base_count) as usize]
        };
        let view = self.point(index);
        let old = view.as_ref().and_then(OldPatch::of);
        let term = view.zip(edit).and_then(|(view, edit)| {
            carry_view_direction_term(
                view.view_direction_term(),
                &view.stored_patch_frame()?,
                &frame_of_record(&record),
                edit,
            )
        });
        let new_index = self.push_record(record, replaces, old.as_ref(), term)?;
        self.deleted_points.insert(index);
        Ok(new_index)
    }

    /// Add a point that the base does not hold, and give back its index.
    ///
    /// The record's observations are stored in image order, as in
    /// [`Self::replace_point`]. Where the base carries the patch surface, the
    /// new point has the rows the record states, and is unmeasured where it
    /// states none, since nothing says which patch's rows it would continue;
    /// a record that states the patch measured with no height row is refused
    /// for that reason. A new point's view-direction term is not fitted.
    pub fn add_point(&mut self, record: PointRecord) -> Result<u32, EditError> {
        self.push_record(record, None, None, None)
    }

    /// Append `record` to the addition set and record what it replaces.
    ///
    /// The validation happens before anything is pushed, so a rejected record
    /// leaves the addition set exactly as it was -- otherwise a caller that
    /// recovers from an error would be reading a set whose columns had stopped
    /// being parallel.
    ///
    /// The record's observations are stored in image order
    /// ([`PointRecord::into_image_order`]), whatever order they were given in,
    /// so the materialised tracks stay sorted by point then image.
    ///
    /// `old` is the patch of the point the record replaces, for the patch
    /// surface ([`Self::surface_rows`]), and `term` the view-direction
    /// coefficients the new point has.
    fn push_record(
        &mut self,
        record: PointRecord,
        replaces: Option<u32>,
        old: Option<&OldPatch>,
        term: Option<[f32; 3]>,
    ) -> Result<u32, EditError> {
        self.validate_record(&record)?;
        let record = record.into_image_order();
        let surface_rows = self.surface_rows(&record, old)?;

        let image_count = self.base.image_count();
        let base_count = self.base.point_count();
        let set = &mut self.added;
        set.points.push(record.point);
        set.observation_counts
            .push(record.observations.len() as u32);
        let local = set.points.len() - 1;
        for obs in &record.observations {
            set.tracks.push(TrackObservation {
                image_index: obs.image_index,
                point_index: local as u32,
            });
        }
        if let ObservationSource::SiftFiles {
            feature_indexes, ..
        } = &mut set.observations
        {
            for obs in &record.observations {
                feature_indexes.push(obs.feature_index.expect("validated present"));
            }
        }
        if let Some(kp) = &mut set.keypoints_xy {
            append_keypoints(kp, &record.observations);
        }
        if let Some(c) = &mut set.observation_confidence {
            for obs in &record.observations {
                c.push(obs.confidence.expect("validated present"));
            }
        }
        // A record that brings readings to a value without them creates the
        // column under its options, the rows added before it not measured. A
        // row is kept only where the record's options are the column's; a
        // record without readings, or under other options, adds rows with
        // nothing measured.
        let brings = record
            .observations
            .iter()
            .any(|o| o.reading.is_some_and(|r| r.is_measured()));
        if set.observation_readings.is_none() && brings {
            if let Some(options) = record.reading_options {
                let before = set.tracks.len() - record.observations.len();
                set.observation_readings = Some(ObservationReadings::not_measured(before, options));
            }
        }
        if let Some(r) = &mut set.observation_readings {
            let same = record.reading_options == Some(r.options);
            for obs in &record.observations {
                r.rows.push(
                    obs.reading
                        .filter(|_| same)
                        .unwrap_or(ObservationReading::NOT_MEASURED),
                );
            }
        }
        if let Some(u) = &mut set.patch_u_halfvec_xyz {
            push_halfvec(u, record.patch_u_halfvec.expect("validated present"));
        }
        if let Some(v) = &mut set.patch_v_halfvec_xyz {
            push_halfvec(v, record.patch_v_halfvec.expect("validated present"));
        }
        if let Some(b) = &mut set.patch_bitmaps_y_x_rgba {
            // The addition set's bitmaps are its own array, never the base's,
            // so taking it out of the `Arc` copies only on the first push after
            // a clone and never touches a shared value.
            let placeholder = Arc::new(Array4::<u8>::zeros((0, 0, 0, 0)));
            let mut owned = Arc::unwrap_or_clone(std::mem::replace(b, placeholder));
            let bitmap = record.patch_bitmap.expect("validated present");
            owned
                .push(Axis(0), bitmap.view())
                .expect("a validated bitmap has the column's row shape");
            *b = Arc::new(owned);
        }
        if let Some(c) = &mut set.normal_confidence {
            c.push(record.normal_confidence.expect("validated present"));
        }
        if let Some(c) = &mut set.point_constraints {
            let (k, d, r) = record.constraint.expect("validated present");
            c.point_constraints.push(k);
            c.constraint_distances.push(d);
            c.constraint_reference_images.push(r);
        }
        if let Some(r) = &mut set.reference_observations {
            r.push(record.reference_observation.expect("validated present"));
        }
        if let Some(m) = &mut set.display_only_references {
            m.push(record.display_only_reference);
        }
        if let (Some(surface), Some((heights, bits, status))) =
            (&mut set.patch_surface, surface_rows)
        {
            // The addition set's surface is its own, as its bitmaps are.
            let surface = Arc::make_mut(surface);
            surface
                .height_codes_y_x
                .push(Axis(0), heights.view())
                .expect("a height row of the surface's resolution");
            surface
                .status
                .push(Axis(0), ndarray::aview0(&status.code()))
                .expect("one status per point");
            for row in &bits {
                surface
                    .visibility_y_x_bits
                    .push_row(ndarray::ArrayView1::from(row.as_slice()))
                    .expect("a visibility row of the surface's width");
            }
        }
        if let Some(terms) = &mut set.view_direction_terms {
            terms.push(term);
        }
        set.rebuild_derived_fields(image_count);
        self.replaces.push(replaces);
        Ok(base_count as u32 + local as u32)
    }

    /// The patch surface rows `record` is stored with, its observations in
    /// image order, where the base carries the surface: its height row, one
    /// visibility row per observation and its status. `old` is the patch of
    /// the point it replaces, `None` for a new point.
    ///
    /// Rows the record states are its statement about its own patch frame,
    /// stored as stated whether or not the frame changed, with the status
    /// [`PointRecord::patch_surface_status`] gives them. A stated height row
    /// is stored with each observation's stated bits, and the default row for
    /// an observation that states none. A record that states no height row
    /// and the status unmeasured gives the point the default rows. Where the
    /// record states no height row and no status, or the status measured, the
    /// old point's rows and status are carried into the record's patch frame
    /// by the rule every edit follows ([`carry_patch_surface_rows`],
    /// [`carry_visibility_row`]), so a new point is unmeasured; a stated
    /// measured status the rule cannot keep is refused. Each observation's
    /// bits are then its stated ones,
    /// or the bits the rule carries from the old observation of the same image
    /// and feature (each old observation used once), or the default row.
    /// Stated bits on a patch that is unmeasured must be the default row,
    /// since nothing states what its texels are. Every row a record states is
    /// checked against the format's rules for its patch, and a refusal is
    /// [`EditError::PatchSurface`].
    #[allow(clippy::type_complexity)]
    fn surface_rows(
        &self,
        record: &PointRecord,
        old: Option<&OldPatch>,
    ) -> Result<Option<(Array2<i8>, Vec<Vec<u8>>, PatchSurfaceStatus)>, EditError> {
        let Some(surface) = self.base.point_set.patch_surface.as_deref() else {
            return Ok(None);
        };
        let r = surface.resolution;
        let row_bytes = surface.visibility_y_x_bits.ncols();
        if let Some(h) = &record.patch_height_codes_y_x {
            if h.shape() != [r, r] {
                return Err(EditError::PatchSurface(format!(
                    "the record's height field is {:?}, and the base's is [{r}, {r}]",
                    h.shape()
                )));
            }
        }
        if let Some(bits) = record
            .observations
            .iter()
            .filter_map(|o| o.patch_visibility_y_x_bits.as_ref())
            .find(|b| b.len() != row_bytes)
        {
            return Err(EditError::PatchSurface(format!(
                "a record observation's visibility bits are {} bytes, and the base's rows \
                 are {row_bytes}",
                bits.len()
            )));
        }
        let new_frame = frame_of_record(record);
        let stated: Option<Vec<i8>> = record
            .patch_height_codes_y_x
            .as_ref()
            .map(|h| h.iter().copied().collect());
        let stated_bits = record
            .observations
            .iter()
            .any(|o| o.patch_visibility_y_x_bits.is_some());
        let (heights, carry, status) = match (stated, record.patch_surface_status) {
            // The record's own statement about its frame: measured unless it
            // says unmeasured, or the frame gives the point no patch surface.
            (Some(heights), stated_status) => {
                let status = stated_status.unwrap_or(if new_frame.has_patch_surface() {
                    PatchSurfaceStatus::Measured
                } else {
                    PatchSurfaceStatus::Unmeasured
                });
                (heights, None, status)
            }
            // No height row and unmeasured: the record forgets the patch's
            // surface, and the point holds the default rows.
            (None, Some(PatchSurfaceStatus::Unmeasured)) => (
                vec![0i8; r * r],
                Some(PatchSurfaceCarry::Unmeasured),
                PatchSurfaceStatus::Unmeasured,
            ),
            // No height row: the rule carries the replaced point's rows. A
            // record that states the patch measured is refused where the rule
            // leaves it unmeasured, since nothing states its rows.
            (None, stated_status) => {
                let mut heights = vec![0i8; r * r];
                let carry = carry_patch_surface_rows(
                    old.map(|o| OldPatchRows {
                        frame: &o.frame,
                        heights: &o.heights,
                        status: o.status,
                    }),
                    &new_frame,
                    PatchFrameEdit::Compared,
                    &mut heights,
                );
                if stated_status == Some(PatchSurfaceStatus::Measured)
                    && carry == PatchSurfaceCarry::Unmeasured
                {
                    return Err(EditError::PatchSurface(format!(
                        "the record states a measured patch surface and no height field, and {}, \
                         so the patch would be unmeasured",
                        why_unmeasured(old, &new_frame)
                    )));
                }
                let status = carry.status();
                (heights, Some(carry), status)
            }
        };
        let mut used = vec![false; old.map_or(0, |o| o.observations.len())];
        let mut bits = Vec::with_capacity(record.observations.len());
        for obs in &record.observations {
            let mut row = vec![0u8; row_bytes];
            match (&obs.patch_visibility_y_x_bits, carry.as_ref()) {
                (Some(b), Some(PatchSurfaceCarry::Unmeasured)) => {
                    carry_visibility_row(
                        &PatchSurfaceCarry::Unmeasured,
                        &new_frame,
                        &heights,
                        None,
                        &mut row,
                    );
                    if *b != row {
                        return Err(EditError::PatchSurface(
                            "the record states visibility bits other than the default row \
                             for a patch whose height field it does not state and that is \
                             unmeasured after the edit"
                                .to_string(),
                        ));
                    }
                }
                (Some(b), _) => row.copy_from_slice(b),
                // A stated height row: the default for an observation that
                // states no bits.
                (None, None) => carry_visibility_row(
                    &PatchSurfaceCarry::Unmeasured,
                    &new_frame,
                    &heights,
                    None,
                    &mut row,
                ),
                (None, Some(carry)) => {
                    let old_row = old.and_then(|o| {
                        let k = (0..o.observations.len()).find(|&k| {
                            let (image, feature, _) = &o.observations[k];
                            !used[k] && *image == obs.image_index && *feature == obs.feature_index
                        })?;
                        used[k] = true;
                        Some(o.observations[k].2.as_slice())
                    });
                    carry_visibility_row(carry, &new_frame, &heights, old_row, &mut row);
                }
            }
            bits.push(row);
        }
        if carry.is_none() || stated_bits {
            check_one_patch(r, &new_frame, &heights, &bits, status)
                .map_err(EditError::PatchSurface)?;
        }
        let heights = Array2::from_shape_vec((r, r), heights).expect("R² codes");
        Ok(Some((heights, bits, status)))
    }

    /// Check a record against the base: its observations name images the base
    /// holds, and it carries exactly the base's columns.
    fn validate_record(&self, record: &PointRecord) -> Result<(), EditError> {
        if record.observations.is_empty() {
            return Err(EditError::NoObservations);
        }
        let image_count = self.base.image_count();
        for (k, obs) in record.observations.iter().enumerate() {
            if obs.image_index as usize >= image_count {
                return Err(EditError::ImageOutOfRange {
                    observation: k,
                    image_index: obs.image_index,
                    image_count,
                });
            }
            check_column(
                "feature_indexes",
                self.has_feature_indexes(),
                obs.feature_index.is_some(),
            )?;
            check_column(
                "keypoints_xy",
                self.has_keypoints(),
                obs.keypoint_xy.is_some(),
            )?;
            check_column(
                "observation_confidence",
                self.has_observation_confidence(),
                obs.confidence.is_some(),
            )?;
        }
        check_column(
            "patch_u_halfvec_xyz",
            self.has_patch_frames(),
            record.patch_u_halfvec.is_some(),
        )?;
        check_column(
            "patch_v_halfvec_xyz",
            self.has_patch_frames(),
            record.patch_v_halfvec.is_some(),
        )?;
        check_column(
            "patch_bitmaps_y_x_rgba",
            self.has_patch_bitmaps(),
            record.patch_bitmap.is_some(),
        )?;
        check_column(
            "normal_confidence",
            self.has_normal_confidence(),
            record.normal_confidence.is_some(),
        )?;
        check_column(
            "point_constraints",
            self.has_point_constraints(),
            record.constraint.is_some(),
        )?;
        check_column(
            "reference_observations",
            self.has_reference_observations(),
            record.reference_observation.is_some(),
        )?;
        if let Some(r) = record.reference_observation {
            if r != NO_REFERENCE_OBSERVATION
                && !(r >= 0 && (r as usize) < record.observations.len())
            {
                return Err(EditError::ReferenceObservationOutOfRange {
                    reference: r,
                    observations: record.observations.len(),
                });
            }
        }
        if let (Some(bitmap), Some(base)) = (
            &record.patch_bitmap,
            &self.base.point_set.patch_bitmaps_y_x_rgba,
        ) {
            let s = base.shape();
            let expected = (s[1], s[2], s[3]);
            let g = bitmap.shape();
            let got = (g[0], g[1], g[2]);
            if got != expected {
                return Err(EditError::PatchBitmapShape { got, expected });
            }
        }
        if let Some((k, _, r)) = record.constraint {
            if !matches!(
                k,
                POINT_CONSTRAINT_FREE | POINT_CONSTRAINT_RANGED | POINT_CONSTRAINT_HELD
            ) {
                return Err(EditError::UnknownConstraint(k));
            }
            if r != NO_REFERENCE_IMAGE && r as usize >= image_count {
                return Err(EditError::ConstraintImageOutOfRange(r));
            }
        }
        Ok(())
    }

    // ── Hashes ───────────────────────────────────────────────────────

    /// The base's content hashes: the ones it arrived with, or the ones a write
    /// of it would store.
    ///
    /// **A base that came from a file is taken at its word.** The file carries
    /// its own hashes and `read` keeps them, so recomputing them would spend a
    /// serialisation of the whole value to arrive at a number already in hand.
    /// On a large reconstruction that is seconds, and it is seconds spent to
    /// learn nothing: the hashes name the file this value was read out of,
    /// which is exactly what a caller asking for a base's identity means.
    ///
    /// Re-deriving them would also answer a subtly different question. It says
    /// what a *save of this value* would store, which is not the same thing
    /// after a convention upgrade, and it is the file on disk that a point id
    /// has to name.
    ///
    /// Checking the stored hashes against the bytes is verification, and
    /// verification is [`sfmtool_sfmr_format::verify_sfmr`]'s job, asked for
    /// deliberately. It is not something a value does to itself every time it
    /// is asked who it is.
    ///
    /// **A base with no stored hash is computed and kept.** That is a value
    /// materialised from an edit, which `EditedReconstruction::materialise`
    /// clears the hashes on precisely because they would name a file whose
    /// content it no longer is.
    pub fn base_content_hash(&self) -> Result<&ContentHash, SfmrError> {
        if let Some(h) = self.base_hash.get() {
            return Ok(h);
        }
        if !self.base.content_hash.content_xxh128.is_empty() {
            let _ = self.base_hash.set(self.base.content_hash.clone());
            return Ok(self.base_hash.get().expect("just set"));
        }
        let hash = self.base.content_xxh128()?;
        // A racing computation produces the same bytes, so whichever lands
        // first is the answer and the other is dropped.
        let _ = self.base_hash.set(hash);
        Ok(self.base_hash.get().expect("just set"))
    }

    /// The content hash of a point edit that creates `records` on this version's
    /// base.
    ///
    /// It is a function of what was added and where, and of nothing else: the
    /// base's `content_xxh128`, then each record's observations as the content
    /// hash of the image that sees it and the pixel it sees it at, then the
    /// point that pixel set triangulates to. So two different additions on one
    /// base hash differently, and the same addition made twice -- in two
    /// sessions, or after an undo -- hashes the same, which is right, since it
    /// is the same point.
    ///
    /// The image's content hash is the base's own per-image hash for that image
    /// (`image_file_hashes` for `embedded_patches`, `sift_content_hashes` for
    /// `sift_files`). The pixel is the inline keypoint when the base carries
    /// one and the `.sift` feature index otherwise, which is what identifies the
    /// sighting in each mode.
    pub fn point_edit_hash(&self, records: &[PointRecord]) -> Result<String, SfmrError> {
        let base = &self.base_content_hash()?.content_xxh128;
        let image_hashes = self
            .base
            .image_file_hashes()
            .or_else(|| self.base.sift_content_hashes());
        let mut h = Xxh3::new();
        h.update(base.as_bytes());
        for record in records {
            h.update(&(record.observations.len() as u64).to_be_bytes());
            for obs in &record.observations {
                match image_hashes {
                    // No per-image hash column at all: the image's name is what
                    // this reconstruction says the image is.
                    None => h.update(
                        self.base.image_set.images[obs.image_index as usize]
                            .name
                            .as_bytes(),
                    ),
                    Some(hashes) => h.update(&hashes[obs.image_index as usize]),
                }
                match obs.keypoint_xy {
                    Some([x, y]) => {
                        h.update(&x.to_be_bytes());
                        h.update(&y.to_be_bytes());
                    }
                    None => h.update(&obs.feature_index.unwrap_or(u32::MAX).to_be_bytes()),
                }
            }
            let p = &record.point;
            for v in [p.position.x, p.position.y, p.position.z, p.w] {
                h.update(&v.to_be_bytes());
            }
        }
        Ok(format_hash(h.digest128()))
    }

    // ── Materialisation ──────────────────────────────────────────────

    /// The plain reconstruction this version is, with every point in its place,
    /// and the map from this version's indexes to that value's.
    ///
    /// A modified point goes back to the base index it replaced, carrying its
    /// new record; a deleted point's slot closes up and the points after it
    /// shift down; a point that is new to this base is appended after the last
    /// base point, in the order the additions were made. The tracks come out of
    /// one merge pass over the base's already-sorted runs, never a re-sort, and
    /// the derived indexes are rebuilt at the end.
    ///
    /// Deterministic (the same value materialises to the same value) and
    /// idempotent (materialising the result, with an empty overlay, changes
    /// nothing and gives the identity map).
    pub fn materialize(&self) -> (SfmrReconstruction, RowMap) {
        let base_count = self.base.point_count();
        // Which record occupies each base slot, and which additions are new.
        let mut occupant: Vec<Option<Source>> = (0..base_count)
            .map(|b| {
                let b = b as u32;
                (!self.deleted_points.contains(&b)).then_some(Source::Base(b))
            })
            .collect();
        let mut appended: Vec<u32> = Vec::new();
        for (a, replaces) in self.replaces.iter().enumerate() {
            let edited = base_count as u32 + a as u32;
            if self.deleted_points.contains(&edited) {
                continue;
            }
            match replaces {
                Some(b) => occupant[*b as usize] = Some(Source::Added(a as u32)),
                None => appended.push(a as u32),
            }
        }

        // The emission order is the materialised order, and the row map falls
        // out of it.
        let mut sources: Vec<Source> = Vec::with_capacity(self.point_count());
        let mut holes: Vec<u32> = Vec::new();
        let mut replaced: Vec<u32> = Vec::new();
        let mut moved: Vec<(u32, u32)> = Vec::new();
        for (b, slot) in occupant.iter().enumerate() {
            match slot {
                None => holes.push(b as u32),
                Some(src) => {
                    if let Source::Added(a) = src {
                        replaced.push(b as u32);
                        moved.push((base_count as u32 + a, sources.len() as u32));
                    }
                    sources.push(*src);
                }
            }
        }
        for a in appended {
            moved.push((base_count as u32 + a, sources.len() as u32));
            sources.push(Source::Added(a));
        }

        let point_set = self.build_point_set(&sources);
        let mut metadata = self.base.metadata.clone();
        metadata.point_count = point_set.points.len() as u32;
        metadata.observation_count = point_set.tracks.len() as u32;
        metadata.image_count = self.base.image_count() as u32;
        metadata.camera_count = self.base.camera_count() as u32;
        metadata.infinity_point_count = point_set.infinity_point_count as u32;
        self.measurements().set_metadata_counts(&mut metadata);
        self.annotations().set_metadata_counts(&mut metadata);

        let recon = SfmrReconstruction {
            workspace_dir: self.base.workspace_dir.clone(),
            metadata,
            // The hashes on a value describe the file it came from, and this
            // value is not that file: it holds the base's points only where the
            // edits left them alone. Carrying them over would name a file whose
            // content this is not, so they are cleared to the state a
            // never-written reconstruction carries.
            // `SfmrReconstruction::content_xxh128` is the live answer.
            content_hash: ContentHash::default(),
            // No overlay edit touches an image, so the whole image set is the
            // base's, thumbnails shared rather than copied.
            image_set: ImageSet {
                thumbnails_y_x_rgb: self.base.image_set.thumbnails_y_x_rgb.clone(),
                image_to_gray: self.base.image_set.image_to_gray.clone(),
                measurements: self.measurements().clone(),
                annotations: self.annotations().clone(),
                ..self.base.image_set.clone()
            },
            point_set,
        };
        // `moved` comes out in emission order, which is base-slot order for the
        // modified points and addition order for the appended ones; both
        // lookups binary-search, so each gets its own sorting.
        let mut by_new = moved.clone();
        by_new.sort_unstable_by_key(|&(_, n)| n);
        moved.sort_unstable_by_key(|&(e, _)| e);
        (
            recon,
            RowMap::materialized(base_count as u32, holes, replaced, moved, by_new),
        )
    }

    /// The materialised point set: every column selected in `sources` order.
    fn build_point_set(&self, sources: &[Source]) -> PointSet {
        let base = &self.base.point_set;
        let n = sources.len();

        let mut points = Vec::with_capacity(n);
        let mut observation_counts = Vec::with_capacity(n);
        let mut tracks = Vec::with_capacity(base.tracks.len());
        let mut obs_rows: Vec<(bool, usize)> = Vec::with_capacity(base.tracks.len());
        for (new_index, src) in sources.iter().enumerate() {
            let (set, local, is_base) = match src {
                Source::Base(b) => (base, *b as usize, true),
                Source::Added(a) => (&self.added, *a as usize, false),
            };
            points.push(set.points[local].clone());
            let start = set.observation_offsets[local];
            let end = set.observation_offsets[local + 1];
            observation_counts.push((end - start) as u32);
            for row in start..end {
                tracks.push(TrackObservation {
                    image_index: set.tracks[row].image_index,
                    point_index: new_index as u32,
                });
                obs_rows.push((is_base, row));
            }
        }

        let point_rows: Vec<(bool, usize)> = sources
            .iter()
            .map(|s| match s {
                Source::Base(b) => (true, *b as usize),
                Source::Added(a) => (false, *a as usize),
            })
            .collect();

        let observations = self.merge_observation_source(&obs_rows);
        let keypoints_xy = self.merge_keypoints(&obs_rows);
        let observation_confidence = base.observation_confidence.as_ref().map(|c| {
            obs_rows
                .iter()
                .map(|&(is_base, row)| {
                    if is_base {
                        c[row]
                    } else {
                        self.added
                            .observation_confidence
                            .as_ref()
                            .expect("column parity")[row]
                    }
                })
                .collect()
        });

        // Present where the base carries readings or an added record brought
        // a measured one; a base row the base has none for is not measured.
        // Present where the base or the addition set carries readings; the
        // addition set's stand under the base's options wherever the base has
        // any (`push_record`).
        let added_readings = self.added.observation_readings.as_ref();
        let observation_readings = base
            .observation_readings
            .as_ref()
            .or(added_readings)
            .map(|r| r.options)
            .map(|options| ObservationReadings {
                rows: obs_rows
                    .iter()
                    .map(|&(is_base, row)| {
                        let from = if is_base {
                            base.observation_readings.as_ref()
                        } else {
                            added_readings
                        };
                        from.map_or(ObservationReading::NOT_MEASURED, |r| r.rows[row])
                    })
                    .collect(),
                options,
            });

        // A point's observations are copied as one run in their stored order,
        // so its index within the run is unchanged.
        let reference_observations = base.reference_observations.as_ref().map(|r| {
            point_rows
                .iter()
                .map(|&(is_base, i)| {
                    if is_base {
                        r[i]
                    } else {
                        self.added
                            .reference_observations
                            .as_ref()
                            .expect("column parity")[i]
                    }
                })
                .collect()
        });
        // An added point carries the mark its record did: a point rewritten
        // through `replace_point` keeps it, and a record an edit built fresh
        // is unmarked.
        let display_only_references = base.display_only_references.as_ref().map(|marks| {
            let added = self
                .added
                .display_only_references
                .as_ref()
                .expect("column parity");
            point_rows
                .iter()
                .map(|&(is_base, i)| if is_base { marks[i] } else { added[i] })
                .collect()
        });

        PointSet {
            points,
            observation_counts,
            tracks,
            observations,
            keypoints_xy,
            observation_confidence,
            observation_readings,
            reference_observations,
            display_only_references,
            patch_u_halfvec_xyz: self.merge_halfvec(&base.patch_u_halfvec_xyz, &point_rows, true),
            patch_v_halfvec_xyz: self.merge_halfvec(&base.patch_v_halfvec_xyz, &point_rows, false),
            patch_bitmaps_y_x_rgba: self.merge_bitmaps(&point_rows),
            patch_bitmaps_for_display: base.patch_bitmaps_for_display,
            has_normals: base.has_normals,
            normal_confidence: base.normal_confidence.as_ref().map(|c| {
                point_rows
                    .iter()
                    .map(|&(is_base, i)| {
                        if is_base {
                            c[i]
                        } else {
                            self.added
                                .normal_confidence
                                .as_ref()
                                .expect("column parity")[i]
                        }
                    })
                    .collect()
            }),
            point_constraints: base.point_constraints.as_ref().map(|c| {
                let added = self
                    .added
                    .point_constraints
                    .as_ref()
                    .expect("column parity");
                let pick = |is_base: bool| if is_base { c } else { added };
                PointConstraintColumns {
                    point_constraints: point_rows
                        .iter()
                        .map(|&(b, i)| pick(b).point_constraints[i])
                        .collect(),
                    constraint_distances: point_rows
                        .iter()
                        .map(|&(b, i)| pick(b).constraint_distances[i])
                        .collect(),
                    constraint_reference_images: point_rows
                        .iter()
                        .map(|&(b, i)| pick(b).constraint_reference_images[i])
                        .collect(),
                }
            }),
            patch_surface: self.merge_patch_surface(&point_rows, &obs_rows),
            view_direction_terms: base.view_direction_terms.as_ref().map(|_| {
                point_rows
                    .iter()
                    .map(|&(is_base, i)| {
                        if is_base { base } else { &self.added }.view_direction_term(i)
                    })
                    .collect()
            }),
            // Restored below from everything above.
            observation_offsets: Vec::new(),
            image_feature_to_point: Vec::new(),
            max_track_feature_index: Vec::new(),
            infinity_point_count: 0,
        }
        .with_derived_fields(self.base.image_count())
    }

    /// The merged patch surface: each point's height row and status and each
    /// observation's bits selected in `point_rows` and `obs_rows` order. An
    /// added point's rows were settled when it was added
    /// ([`Self::surface_rows`]), so nothing here carries a patch.
    ///
    /// The base's columns are shared outright when the materialisation moves
    /// and replaces no row, as [`Self::merge_bitmaps`] shares the bitmaps.
    fn merge_patch_surface(
        &self,
        point_rows: &[(bool, usize)],
        obs_rows: &[(bool, usize)],
    ) -> Option<Arc<sfmtool_sfmr_format::PatchSurfaceColumns>> {
        let base = self.base.point_set.patch_surface.as_ref()?;
        let added = self.added.patch_surface.as_ref().expect("column parity");
        let in_place = |rows: &[(bool, usize)], count: usize| {
            rows.len() == count
                && rows
                    .iter()
                    .enumerate()
                    .all(|(i, &(is_base, row))| is_base && row == i)
        };
        if in_place(point_rows, base.height_codes_y_x.shape()[0])
            && in_place(obs_rows, base.visibility_y_x_bits.nrows())
        {
            return Some(Arc::clone(base));
        }
        let r = base.resolution;
        let mut heights = Array3::<i8>::zeros((point_rows.len(), r, r));
        for (i, &(is_base, row)) in point_rows.iter().enumerate() {
            let src = if is_base { base } else { added };
            heights
                .index_axis_mut(Axis(0), i)
                .assign(&src.height_codes_y_x.index_axis(Axis(0), row));
        }
        let mut bits = Array2::<u8>::zeros((obs_rows.len(), base.visibility_y_x_bits.ncols()));
        for (i, &(is_base, row)) in obs_rows.iter().enumerate() {
            let src = if is_base { base } else { added };
            bits.row_mut(i).assign(&src.visibility_y_x_bits.row(row));
        }
        let status: Array1<u8> = point_rows
            .iter()
            .map(|&(is_base, row)| if is_base { base } else { added }.status[row])
            .collect();
        Some(Arc::new(sfmtool_sfmr_format::PatchSurfaceColumns {
            resolution: r,
            height_codes_y_x: heights,
            visibility_y_x_bits: bits,
            status,
        }))
    }

    /// The merged `(M, 2)` keypoint column, its rows selected in `obs_rows`
    /// order, where the base carries one.
    fn merge_keypoints(&self, obs_rows: &[(bool, usize)]) -> Option<Array2<f32>> {
        let b = self.base.point_set.keypoints_xy.as_ref()?;
        let a = self.added.keypoints_xy.as_ref().expect("column parity");
        let mut out = Array2::<f32>::zeros((obs_rows.len(), 2));
        for (i, &(is_base, row)) in obs_rows.iter().enumerate() {
            let src = if is_base { b } else { a };
            out[[i, 0]] = src[[row, 0]];
            out[[i, 1]] = src[[row, 1]];
        }
        Some(out)
    }

    /// The merged observation source: the feature indexes selected in
    /// `obs_rows` order, the per-image hashes taken from the base unchanged
    /// (no overlay edit touches an image).
    fn merge_observation_source(&self, obs_rows: &[(bool, usize)]) -> ObservationSource {
        let base = &self.base.point_set;
        match (&base.observations, &self.added.observations) {
            (
                ObservationSource::SiftFiles {
                    feature_indexes,
                    feature_tool_hashes,
                    sift_content_hashes,
                },
                ObservationSource::SiftFiles {
                    feature_indexes: added_features,
                    ..
                },
            ) => ObservationSource::SiftFiles {
                feature_indexes: obs_rows
                    .iter()
                    .map(|&(is_base, row)| {
                        if is_base {
                            feature_indexes[row]
                        } else {
                            added_features[row]
                        }
                    })
                    .collect(),
                feature_tool_hashes: feature_tool_hashes.clone(),
                sift_content_hashes: sift_content_hashes.clone(),
            },
            (
                ObservationSource::EmbeddedPatches { image_file_hashes },
                ObservationSource::EmbeddedPatches { .. },
            ) => ObservationSource::EmbeddedPatches {
                image_file_hashes: image_file_hashes.clone(),
            },
            // `new` builds the addition set from the base's variant and nothing
            // can change either afterwards.
            _ => unreachable!("the addition set is always the base's mode"),
        }
    }

    /// The merged `(P, 3)` half-vector column, `u` when `is_u` and `v`
    /// otherwise.
    fn merge_halfvec(
        &self,
        base: &Option<Array2<f32>>,
        point_rows: &[(bool, usize)],
        is_u: bool,
    ) -> Option<Array2<f32>> {
        let base = base.as_ref()?;
        let added = if is_u {
            self.added.patch_u_halfvec_xyz.as_ref()
        } else {
            self.added.patch_v_halfvec_xyz.as_ref()
        }
        .expect("column parity");
        let mut out = Array2::<f32>::zeros((point_rows.len(), 3));
        for (i, &(is_base, row)) in point_rows.iter().enumerate() {
            let src = if is_base { base } else { added };
            for c in 0..3 {
                out[[i, c]] = src[[row, c]];
            }
        }
        Some(out)
    }

    /// The merged patch-bitmap column.
    ///
    /// The base's array is shared outright when the materialisation neither
    /// moves a row nor replaces one, which is the common case of a version that
    /// edited no patch: the bitmaps are the heaviest column in the value and a
    /// copy of them costs more than everything else here put together.
    fn merge_bitmaps(&self, point_rows: &[(bool, usize)]) -> Option<Arc<Array4<u8>>> {
        let base = self.base.point_set.patch_bitmaps_y_x_rgba.as_ref()?;
        let added = self
            .added
            .patch_bitmaps_y_x_rgba
            .as_ref()
            .expect("column parity");
        let in_place = point_rows.len() == base.shape()[0]
            && point_rows
                .iter()
                .enumerate()
                .all(|(i, &(is_base, row))| !is_base || row == i);
        if in_place {
            let changed: Vec<usize> = point_rows
                .iter()
                .enumerate()
                .filter(|&(i, &(is_base, row))| {
                    !is_base && added.index_axis(Axis(0), row) != base.index_axis(Axis(0), i)
                })
                .map(|(i, _)| i)
                .collect();
            if changed.is_empty() {
                return Some(Arc::clone(base));
            }
            let mut out = (**base).clone();
            for i in changed {
                let (_, row) = point_rows[i];
                out.index_axis_mut(Axis(0), i)
                    .assign(&added.index_axis(Axis(0), row));
            }
            return Some(Arc::new(out));
        }
        let s = base.shape();
        let mut out = Array4::<u8>::zeros((point_rows.len(), s[1], s[2], s[3]));
        for (i, &(is_base, row)) in point_rows.iter().enumerate() {
            let src = if is_base { base } else { added };
            out.index_axis_mut(Axis(0), i)
                .assign(&src.index_axis(Axis(0), row));
        }
        Some(Arc::new(out))
    }
}

/// A point's patch frame, surface rows and status, read before an edit
/// replaces it.
struct OldPatch {
    frame: StoredPatchFrame,
    heights: Vec<i8>,
    status: PatchSurfaceStatus,
    /// Each observation's image, feature and visibility bits.
    observations: Vec<(u32, Option<u32>, Vec<u8>)>,
}

impl OldPatch {
    /// The patch of the point `view` reads, or `None` where its set carries
    /// no patch surface or no patch frame.
    fn of(view: &PointView<'_>) -> Option<Self> {
        let heights = view.patch_height_codes_y_x()?.iter().copied().collect();
        let status = view.patch_surface_status()?;
        let frame = view.stored_patch_frame()?;
        let features = view.feature_indexes();
        let observations = view
            .observations()
            .iter()
            .enumerate()
            .map(|(k, o)| {
                (
                    o.image_index,
                    features.map(|f| f[k]),
                    view.patch_visibility_y_x_bits(k)
                        .map(|b| b.to_vec())
                        .unwrap_or_default(),
                )
            })
            .collect();
        Some(Self {
            frame,
            heights,
            status,
            observations,
        })
    }
}

/// Why the rule leaves a patch unmeasured that a record states measured with
/// no height row: the first of the reasons [`carry_patch_surface_rows`] reads
/// that holds.
fn why_unmeasured(old: Option<&OldPatch>, new: &StoredPatchFrame) -> &'static str {
    match old {
        None => "the point is new and has no old patch surface to carry",
        Some(o) if o.status == PatchSurfaceStatus::Unmeasured => {
            "the replaced point's patch is unmeasured"
        }
        Some(_) if !new.has_patch_surface() => {
            "the record's patch frame gives the point no patch surface"
        }
        Some(o) if (o.frame.w == 0.0) != (new.w == 0.0) => {
            "the point crossed between finite and infinite"
        }
        Some(_) => {
            "the old surface cannot be carried into the record's patch frame (less than \
             half of it, or no centre texel, is left, or the frame is not finite)"
        }
    }
}

/// Check one patch's surface rows, `heights` and one visibility row per
/// observation, and its status against the format's rules
/// ([`sfmtool_sfmr_format::validate_patch_surface`]) for its patch frame.
fn check_one_patch(
    r: usize,
    frame: &StoredPatchFrame,
    heights: &[i8],
    bits: &[Vec<u8>],
    status: PatchSurfaceStatus,
) -> Result<(), String> {
    let row_bytes = sfmtool_sfmr_format::visibility_row_bytes(r).unwrap_or(0);
    let surface = sfmtool_sfmr_format::PatchSurfaceColumns {
        resolution: r,
        height_codes_y_x: Array3::from_shape_vec((1, r, r), heights.to_vec())
            .map_err(|e| e.to_string())?,
        visibility_y_x_bits: Array2::from_shape_vec((bits.len(), row_bytes), bits.concat())
            .map_err(|e| e.to_string())?,
        status: Array1::from_elem(1, status.code()),
    };
    let point_indexes = vec![0u32; bits.len()];
    sfmtool_sfmr_format::validate_patch_surface(
        &surface,
        &sfmtool_sfmr_format::PatchSurfaceContext {
            w: &[frame.w],
            frame: Some((&frame.u, &frame.v)),
            point_indexes: &point_indexes,
            bitmap_resolution: None,
        },
    )
}

/// Where a materialised row comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    /// The base's point at this index.
    Base(u32),
    /// The addition set's point at this local index.
    Added(u32),
}

/// What one edit did to point indexes.
///
/// It is what a caller holding an index across an edit follows: a selection, a
/// copied id, a row of a panel's prepared state. Every case is stored as what
/// it is rather than as a pair of dense arrays, so a map is the size of the
/// edit that made it: a list of indexes, or a row map, or the few steps one
/// bulk edit took.
///
/// A map is **per step, not per index space**. [`PointMap::Removed`] is what a
/// point edit did (indexes are stable, so it says only which ones stopped
/// resolving); a [`PointMap::Chain`] of two [`PointMap::Rows`] is what a bulk
/// edit's materialisation and renumbering did. Both answer the same question,
/// [`PointMap::forward`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PointMap {
    /// A point edit. Indexes are stable across it, so the map is only the
    /// indexes that stopped resolving, ascending.
    Removed(Vec<u32>),
    /// A point edit that **modified** points: each pair is the index a point
    /// held before the step and the one it took after it.
    ///
    /// Delete-and-re-add gives a modified point a new index while it stays the
    /// same point, so this is what carries a selection, a copied id and a
    /// panel's prepared state across the edit. Every index not named is
    /// unchanged, which is what makes the map the size of the edit.
    Replaced(Vec<(u32, u32)>),
    /// A point edit that **created** points, naming the indexes they took.
    ///
    /// Every index the version already held is unchanged, so the forward
    /// direction is the identity; the created ones are what the inverse has no
    /// answer for, which is how an undo drops a selection that sits on one
    /// rather than carrying it back to an index that held nothing.
    Created(Vec<u32>),
    /// A whole-value edit's row map: a materialisation's, or the one
    /// [`RowMap::by_scan`] reads off a bulk edit's input and output.
    Rows(RowMap),
    /// The steps one edit took, applied in order.
    Chain(Vec<PointMap>),
}

impl PointMap {
    /// Where the index `before` this step lands after it, or `None` when the
    /// point it named is gone.
    pub fn forward(&self, before: u32) -> Option<u32> {
        match self {
            PointMap::Removed(removed) => is_live(removed, before).then_some(before),
            PointMap::Replaced(moves) => Some(
                moves
                    .iter()
                    .find(|&&(from, _)| from == before)
                    .map_or(before, |&(_, to)| to),
            ),
            PointMap::Created(_) => Some(before),
            PointMap::Rows(map) => map.forward(before),
            PointMap::Chain(steps) => steps
                .iter()
                .try_fold(before, |index, step| step.forward(index)),
        }
    }

    /// Where the index `after` this step came from, or `None` when this step
    /// created the point it names.
    pub fn inverse(&self, after: u32) -> Option<u32> {
        match self {
            PointMap::Removed(removed) => is_live(removed, after).then_some(after),
            PointMap::Replaced(moves) => Some(
                moves
                    .iter()
                    .find(|&&(_, to)| to == after)
                    .map_or(after, |&(from, _)| from),
            ),
            PointMap::Created(created) => (!created.contains(&after)).then_some(after),
            PointMap::Rows(map) => map.inverse(after),
            PointMap::Chain(steps) => steps
                .iter()
                .rev()
                .try_fold(after, |index, step| step.inverse(index)),
        }
    }
}

/// Whether `index` survived a step that removed `removed` (ascending).
fn is_live(removed: &[u32], index: u32) -> bool {
    removed.binary_search(&index).is_err()
}

/// Whether a record's column presence matches the base's.
fn check_column(column: &'static str, base_has: bool, record_has: bool) -> Result<(), EditError> {
    if base_has == record_has {
        Ok(())
    } else {
        Err(EditError::ColumnMismatch { column, base_has })
    }
}

/// Append each observation's keypoint to a `(M, 2)` column.
fn append_keypoints(kp: &mut Array2<f32>, observations: &[RecordObservation]) {
    for obs in observations {
        let [x, y] = obs.keypoint_xy.expect("validated present");
        kp.push_row(ndarray::ArrayView1::from(&[x, y]))
            .expect("a two-column row always fits a two-column array");
    }
}

/// The patch frame `record` states, with zero vectors where it states none.
fn frame_of_record(record: &PointRecord) -> StoredPatchFrame {
    let position = &record.point.position;
    StoredPatchFrame {
        position: [position.x, position.y, position.z],
        w: record.point.w,
        u: record.patch_u_halfvec.unwrap_or_default(),
        v: record.patch_v_halfvec.unwrap_or_default(),
    }
}

/// Append one row to a `(P, 3)` half-vector column.
fn push_halfvec(arr: &mut Array2<f32>, v: [f32; 3]) {
    arr.push_row(ndarray::ArrayView1::from(&v))
        .expect("a three-column row always fits a three-column array");
}

/// An empty point set carrying exactly `base`'s columns, over `image_count`
/// images.
///
/// The per-image hash vectors are the base's: they are measured per image, the
/// overlay changes no image, and a point set whose hash vectors did not match
/// the image count would fail its own validation.
fn empty_like(base: &PointSet, image_count: usize) -> PointSet {
    let observations = match &base.observations {
        ObservationSource::SiftFiles {
            feature_tool_hashes,
            sift_content_hashes,
            ..
        } => ObservationSource::SiftFiles {
            feature_indexes: Vec::new(),
            feature_tool_hashes: feature_tool_hashes.clone(),
            sift_content_hashes: sift_content_hashes.clone(),
        },
        ObservationSource::EmbeddedPatches { image_file_hashes } => {
            ObservationSource::EmbeddedPatches {
                image_file_hashes: image_file_hashes.clone(),
            }
        }
    };
    PointSet {
        points: Vec::new(),
        tracks: Vec::new(),
        observation_counts: Vec::new(),
        observations,
        keypoints_xy: base
            .keypoints_xy
            .as_ref()
            .map(|_| Array2::<f32>::zeros((0, 2))),
        patch_u_halfvec_xyz: base
            .patch_u_halfvec_xyz
            .as_ref()
            .map(|_| Array2::<f32>::zeros((0, 3))),
        patch_v_halfvec_xyz: base
            .patch_v_halfvec_xyz
            .as_ref()
            .map(|_| Array2::<f32>::zeros((0, 3))),
        patch_bitmaps_y_x_rgba: base.patch_bitmaps_y_x_rgba.as_ref().map(|b| {
            let s = b.shape();
            Arc::new(Array4::<u8>::zeros((0, s[1], s[2], s[3])))
        }),
        patch_bitmaps_for_display: base.patch_bitmaps_for_display,
        has_normals: base.has_normals,
        normal_confidence: base.normal_confidence.as_ref().map(|_| Vec::new()),
        point_constraints: base
            .point_constraints
            .as_ref()
            .map(|_| PointConstraintColumns::all_free(0)),
        observation_confidence: base.observation_confidence.as_ref().map(|_| Vec::new()),
        // Present with the base's options where it has readings; otherwise
        // created by the first record that brings readings, under its options
        // (`add_record`), so an edit can bring readings to a base without them.
        observation_readings: base
            .observation_readings
            .as_ref()
            .map(|r| ObservationReadings::not_measured(0, r.options)),
        reference_observations: base.reference_observations.as_ref().map(|_| Vec::new()),
        // Present with the base's marks, so a rewritten point keeps its own.
        display_only_references: base.display_only_references.as_ref().map(|_| Vec::new()),
        // At the base's resolution, so an added point's rows join its columns.
        patch_surface: base.patch_surface.as_ref().map(|s| {
            Arc::new(sfmtool_sfmr_format::PatchSurfaceColumns {
                resolution: s.resolution,
                height_codes_y_x: Array3::zeros((0, s.resolution, s.resolution)),
                visibility_y_x_bits: Array2::zeros((0, s.visibility_y_x_bits.ncols())),
                status: Array1::zeros(0),
            })
        }),
        view_direction_terms: base.view_direction_terms.as_ref().map(|_| Vec::new()),
        observation_offsets: vec![0],
        image_feature_to_point: vec![HashMap::new(); image_count],
        max_track_feature_index: vec![0; image_count],
        infinity_point_count: 0,
    }
}

impl PointSet {
    /// This set with its derived indexes restored, as an expression.
    ///
    /// The materialisation builds its columns and then needs the indexes; a
    /// method that consumes and returns keeps that a single expression rather
    /// than a `let mut` whose intermediate value is invalid.
    fn with_derived_fields(mut self, image_count: usize) -> Self {
        self.rebuild_derived_fields(image_count);
        self
    }
}

#[cfg(test)]
mod tests;
