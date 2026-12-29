// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The view-direction terms a reconstruction holds, and the one rule every
//! edit follows for them.
//!
//! A point's term is three coefficients, in stops, along the unit vectors of
//! its patch frame's `u` and `v` and along its outward normal: its patch is
//! `b · d` stops brighter from the unit direction `d` than the light the term
//! leaves. [`PointSet::view_direction_terms`] holds one per point beside the
//! other per-point columns, so that a removal, a subset or a reordering of
//! points carries it by its row map; the figures the terms were fitted under
//! are in the colour model's calibration record. An edit that changes a
//! patch's frame turns the coefficients into the new one, keeps them or drops
//! them by [`carry_view_direction_term`], which every edit reaches through
//! [`PointSet::carry_patch_surface`] or
//! [`EditedReconstruction::replace_point`](super::super::EditedReconstruction::replace_point).
//! `specs/core/reconstruction/colour-model.md` § "The view-direction terms"
//! is the design.

use std::borrow::Cow;

use nalgebra::{Matrix3, Vector3};
use ndarray::{Array1, Array2};
use sfmtool_sfmr_format::{
    validate_view_direction_terms, ColourModelColumns, ViewDirectionStatus,
    ViewDirectionTermColumns, ViewDirectionTermContext, ViewDirectionTermFigures,
};

use super::{ImageSet, PatchFrameEdit, PointSet, SfmrReconstruction, StoredPatchFrame};
use crate::geometry::RigidTransform;
use crate::patch::cloud::OrientedPatch;
use crate::reconstruction::colour_model::ColourModelError;
use crate::reconstruction::inconsistent_colour::direction_term::{
    direction_to_camera, in_patch_frame,
};
use crate::reconstruction::PointView;
use crate::{CameraIntrinsics, RotQuaternion};

/// The largest relative change of a half-extent's length that is the
/// rounding of its three `float32` components rather than a change of the
/// patch's size. The rounding of a turned vector is under `1e-7` of its
/// length; this is a hundred times that.
const HALF_EXTENT_ROUNDING: f64 = 1e-5;

/// The view-direction term of a point after an edit that takes its patch
/// frame from `old` to `new`, given `term`, its coefficients before the edit
/// (`None` for a point whose term is not fitted).
///
/// The term is a function of the direction the patch is seen from, linear in
/// it, and an edit keeps the function while the patch stays the same piece of
/// surface:
///
/// - where the point is at infinity or its frame gives no normal, before or
///   after, it has no term;
/// - [`PatchFrameEdit::PositiveSimilarity`] turns the directions and the
///   frame together, so the coefficients stay;
/// - [`PatchFrameEdit::Reflection`] negates every direction while the normal
///   only turns, so the coefficient along the normal changes sign;
/// - otherwise the coefficients are turned with the frame: with `R` the
///   matrix whose columns are the unit `u`, the unit `v` and the normal,
///   `b′ = R′⁻¹ R b`, which is `R′ᵀ R b` for a frame of perpendicular axes.
///   A frame whose `u` and `v` are the same keeps the same bits;
/// - for [`PatchFrameEdit::Compared`], a patch whose half-extents changed in
///   length is another piece of surface and has no term. For
///   [`PatchFrameEdit::MovedAtAngularSize`] the length follows the point's
///   distance and says nothing of the kind, so the term is kept;
/// - where a turned coefficient has no finite `float16` (a magnitude of
///   65,520 or more), the point has no term, since a file could not hold it.
///
/// A move of the centre alone keeps the term, whatever its direction.
///
/// ```
/// use sfmtool_core::reconstruction::{
///     carry_view_direction_term, PatchFrameEdit, StoredPatchFrame,
/// };
/// let old = StoredPatchFrame {
///     position: [0.0, 0.0, 5.0],
///     w: 1.0,
///     u: [0.1, 0.0, 0.0],
///     v: [0.0, 0.1, 0.0],
/// };
/// // A quarter turn about the normal: what was along `u` is along `-v`.
/// let new = StoredPatchFrame { u: [0.0, 0.1, 0.0], v: [-0.1, 0.0, 0.0], ..old };
/// let term = Some([0.5, 0.25, -0.125]);
/// let turned = carry_view_direction_term(term, &old, &new, PatchFrameEdit::Compared);
/// assert_eq!(turned, Some([0.25, -0.5, -0.125]));
/// // A patch of twice the size covers another piece of surface.
/// let grown = StoredPatchFrame { u: [0.2, 0.0, 0.0], v: [0.0, 0.2, 0.0], ..old };
/// assert_eq!(carry_view_direction_term(term, &old, &grown, PatchFrameEdit::Compared), None);
/// ```
pub fn carry_view_direction_term(
    term: Option<[f32; 3]>,
    old: &StoredPatchFrame,
    new: &StoredPatchFrame,
    edit: PatchFrameEdit,
) -> Option<[f32; 3]> {
    let term = term?;
    let can_have = |f: &StoredPatchFrame| f.w != 0.0 && f.has_patch_surface();
    if !can_have(old) || !can_have(new) {
        return None;
    }
    match edit {
        PatchFrameEdit::PositiveSimilarity => return Some(term),
        PatchFrameEdit::Reflection => return Some([term[0], term[1], -term[2]]),
        PatchFrameEdit::Compared | PatchFrameEdit::MovedAtAngularSize => {}
    }
    if old.u == new.u && old.v == new.v {
        return Some(term);
    }
    let vector = |a: [f32; 3]| Vector3::from(a.map(f64::from));
    if edit == PatchFrameEdit::Compared {
        let resized = |a: [f32; 3], b: [f32; 3]| {
            let (a, b) = (vector(a).norm(), vector(b).norm());
            (b - a).abs() > HALF_EXTENT_ROUNDING * a
        };
        if resized(old.u, new.u) || resized(old.v, new.v) {
            return None;
        }
    }
    let axes = |f: &StoredPatchFrame| {
        let (u, v) = (vector(f.u), vector(f.v));
        Matrix3::from_columns(&[u.normalize(), v.normalize(), u.cross(&v).normalize()])
    };
    let turned = axes(new).try_inverse()? * axes(old) * vector(term);
    let turned = [turned.x, turned.y, turned.z].map(|b| b as f32);
    let storable = |b: &f32| half::f16::from_f32(*b).is_finite();
    turned.iter().all(storable).then_some(turned)
}

/// The size of the view-direction term `coefficients`: their length,
/// `√(b_u² + b_v² + b_n²)`, in stops. It is the most the term can change a
/// patch's brightness by, between a direction square to the vector they make
/// and that vector's own.
pub fn view_direction_term_size_stops(coefficients: [f32; 3]) -> f32 {
    Vector3::from(coefficients.map(f64::from)).norm() as f32
}

/// What the view-direction term `coefficients` says of the direction
/// `direction`, given along the same patch frame's `u`, `v` and normal:
/// `b · d`, in stops.
pub fn view_direction_term_stops(coefficients: [f32; 3], direction: [f64; 3]) -> f64 {
    Vector3::from(coefficients.map(f64::from)).dot(&Vector3::from(direction))
}

/// The unit direction image `image` of `image_set` sees `patch` from, along
/// the patch's `u`, `v` and normal: from the centre of the patch slid onto
/// the image's keypoint `keypoint`
/// ([`OrientedPatch::seen_at_keypoint`]), where it has one, to the camera
/// centre. It is the direction the colour model fits and applies a
/// view-direction term by.
///
/// `camera` is the image's own intrinsics
/// ([`ImageSet::image_intrinsics`]). `None` where the image is not posed or
/// `image_set` does not hold it, and for a patch at infinity, which every
/// image sees from one direction and which has no term.
///
/// ```
/// use sfmtool_core::reconstruction::{
///     view_direction_in_patch_frame, view_direction_term_stops, EditedReconstruction,
/// };
///
/// # fn read(recon: &EditedReconstruction, index: u32, image: usize) {
/// let image_set = &recon.base.image_set;
/// let view = recon.point(index).expect("a live point");
/// // The brightness the point's term predicts from the centre of the patch
/// // to the image's camera, in stops.
/// let stops = view.view_direction_term().and_then(|term| {
///     let camera = image_set.image_intrinsics(image);
///     let direction =
///         view_direction_in_patch_frame(image_set, &camera, &view.patch_frame()?, image, None)?;
///     Some(view_direction_term_stops(term, direction))
/// });
/// # let _ = stops;
/// # }
/// ```
pub fn view_direction_in_patch_frame(
    image_set: &ImageSet,
    camera: &CameraIntrinsics,
    patch: &OrientedPatch,
    image: usize,
    keypoint: Option<[f64; 2]>,
) -> Option<[f64; 3]> {
    if patch.w == 0.0 {
        return None;
    }
    let image = image_set.images.get(image).filter(|i| i.is_posed())?;
    let cam_from_world = RigidTransform::new(
        RotQuaternion::from_nalgebra(image.quaternion_wxyz),
        image.translation_xyz,
    );
    let seen = patch.seen_at_keypoint(camera, &cam_from_world, keypoint);
    let direction = direction_to_camera(patch, seen.center.coords, &cam_from_world);
    Some(in_patch_frame(patch, &direction))
}

/// What a point's view-direction term says of one of its views.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewDirectionTermValue {
    /// The term from the view's direction, `b · d`, in stops.
    pub stops: f64,
    /// Whether the colour model holds the view's image as calibrated. A
    /// calibration fits the term to such views alone, so
    /// [`view_direction_term_range_stops`] reads no other.
    pub image_calibrated: bool,
}

/// What `view`'s view-direction term says of each of its observations, in
/// their stored order, or `None` where the point has no term, is at infinity
/// or has no patch frame.
///
/// An observation's direction is [`view_direction_in_patch_frame`]'s, at its
/// stored keypoint. An entry is `None` for an observation of an image that is not
/// posed or that `image_set` does not hold.
///
/// `intrinsics` is `image_set`'s
/// [`all_image_intrinsics`](ImageSet::all_image_intrinsics), which a caller
/// that reads many points builds once.
///
/// ```
/// use sfmtool_core::reconstruction::{
///     view_direction_term_range_stops, view_direction_term_values, EditedReconstruction,
/// };
///
/// # fn read(recon: &EditedReconstruction, index: u32) {
/// let image_set = &recon.base.image_set;
/// let intrinsics = image_set.all_image_intrinsics();
/// let range = recon
///     .point(index)
///     .and_then(|view| view_direction_term_values(image_set, &intrinsics, &view))
///     .and_then(|values| view_direction_term_range_stops(&values));
/// # let _ = range;
/// # }
/// ```
pub fn view_direction_term_values(
    image_set: &ImageSet,
    intrinsics: &[Cow<'_, CameraIntrinsics>],
    view: &PointView<'_>,
) -> Option<Vec<Option<ViewDirectionTermValue>>> {
    let term = view.view_direction_term()?;
    let patch = view.patch_frame().filter(|patch| patch.w != 0.0)?;
    let records = image_set.colour_model().model().images();
    let value = |k: usize, i: usize| {
        let keypoint = view.keypoint_xy(k).map(|xy| xy.map(f64::from));
        let direction =
            view_direction_in_patch_frame(image_set, intrinsics.get(i)?, &patch, i, keypoint)?;
        Some(ViewDirectionTermValue {
            stops: view_direction_term_stops(term, direction),
            image_calibrated: records.get(i).is_some_and(|record| record.calibrated),
        })
    };
    Some(
        (view.observations().iter().enumerate())
            .map(|(k, observation)| value(k, observation.image_index as usize))
            .collect(),
    )
}

/// The range over the views of a view-direction term, in stops: the largest
/// less the smallest of its `values` over the observations of calibrated
/// images, or `None` with no such observation. It is `0` with one.
pub fn view_direction_term_range_stops(values: &[Option<ViewDirectionTermValue>]) -> Option<f32> {
    let (lo, hi) = calibrated_extremes(values);
    (lo <= hi).then_some((hi - lo) as f32)
}

/// The mean over the views of a view-direction term, in stops: that of its
/// `values` over the observations of calibrated images, or `None` with no
/// such observation.
pub fn view_direction_term_mean_stops(values: &[Option<ViewDirectionTermValue>]) -> Option<f64> {
    let calibrated = (values.iter().flatten()).filter(|value| value.image_calibrated);
    let (sum, count) = calibrated.fold((0.0, 0_usize), |(sum, count), value| {
        (sum + value.stops, count + 1)
    });
    (count > 0).then(|| sum / count as f64)
}

/// The smallest and the largest of `values` over the observations of
/// calibrated images, in stops, or `(∞, -∞)` with no such observation.
fn calibrated_extremes(values: &[Option<ViewDirectionTermValue>]) -> (f64, f64) {
    let calibrated = (values.iter().flatten()).filter(|value| value.image_calibrated);
    calibrated.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), value| {
        (lo.min(value.stops), hi.max(value.stops))
    })
}

/// What drawing a point's patch as seen from another direction needs of the
/// values its view-direction term takes over its views, in stops: the value
/// the stored bitmap already holds, and the values the term is held between.
///
/// They are `f32`, which a shader reads: it holds a value of a few stops to
/// about a millionth of a stop, far under one 8-bit level of the drawing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewDirectionTermBounds {
    /// The term from the reference observation's direction, `b · d_ref`.
    pub reference_stops: f32,
    /// The smallest value over the observations of calibrated images and the
    /// reference observation.
    pub lowest_stops: f32,
    /// The largest value over the same observations.
    pub highest_stops: f32,
}

/// The [`ViewDirectionTermBounds`] of a point whose term takes `values` over
/// its observations ([`view_direction_term_values`]) and whose bitmap is the
/// render of its observation `reference_observation`, as
/// [`PointSet::reference_observations`] states it.
///
/// The reference observation counts whether or not its image is calibrated,
/// so `reference_stops` is never outside the other two. `None` where there is
/// no reference (`-1`, or past the observations), where its image gives no
/// direction, and where a bound is not finite.
///
/// ```
/// use sfmtool_core::reconstruction::{view_direction_term_bounds, ViewDirectionTermValue};
///
/// let value = |stops, image_calibrated| Some(ViewDirectionTermValue { stops, image_calibrated });
/// let values = [value(0.25, true), value(-0.5, true), value(1.0, false), None];
/// let bounds = view_direction_term_bounds(&values, 0).unwrap();
/// assert_eq!(bounds.reference_stops, 0.25);
/// assert_eq!((bounds.lowest_stops, bounds.highest_stops), (-0.5, 0.25));
/// assert_eq!(view_direction_term_bounds(&values, -1), None);
/// ```
pub fn view_direction_term_bounds(
    values: &[Option<ViewDirectionTermValue>],
    reference_observation: i32,
) -> Option<ViewDirectionTermBounds> {
    let reference = usize::try_from(reference_observation).ok()?;
    let reference = (*values.get(reference)?)?.stops;
    let (lo, hi) = calibrated_extremes(values);
    let [reference_stops, lowest_stops, highest_stops] =
        [reference, lo.min(reference), hi.max(reference)].map(|stops| stops as f32);
    [reference_stops, lowest_stops, highest_stops]
        .iter()
        .all(|stops| stops.is_finite())
        .then_some(ViewDirectionTermBounds {
            reference_stops,
            lowest_stops,
            highest_stops,
        })
}

impl PointSet {
    /// Whether a calibration of the colour model can fit point `p` a term,
    /// given enough views: the point is finite, its patch frame gives a
    /// normal, and no constraint holds or ranges it.
    pub fn can_have_view_direction_term(&self, p: usize) -> bool {
        self.stored_patch_frame(p)
            .is_some_and(|frame| frame.w != 0.0 && frame.has_patch_surface())
            && !self.is_held_or_ranged(p)
    }

    /// Point `p`'s view-direction coefficients along its patch frame's unit
    /// `u`, unit `v` and outward normal, in stops, or `None` where its term is
    /// not fitted.
    pub fn view_direction_term(&self, p: usize) -> Option<[f32; 3]> {
        self.view_direction_terms.as_ref()?.get(p).copied()?
    }

    /// Whether some point has a view-direction term.
    pub fn has_view_direction_terms(&self) -> bool {
        (self.view_direction_terms.iter().flatten()).any(Option::is_some)
    }

    /// Give this set, which an edit built from `old`, the view-direction
    /// terms the edit leaves: `old`'s moved with their points, each carried
    /// into its new frame by [`carry_view_direction_term`].
    ///
    /// `point_rows[q]` is the point of `old` that new point `q` is, `None`
    /// for a new point, whose term is not fitted. Call it once the set's
    /// points and frames are final; [`Self::carry_patch_surface`] does, so an
    /// edit that calls that needs no call of its own.
    pub fn carry_view_direction_terms(
        &mut self,
        old: &PointSet,
        point_rows: &[Option<usize>],
        edit: PatchFrameEdit,
    ) {
        self.view_direction_terms = None;
        if !old.has_view_direction_terms() {
            return;
        }
        let terms: Vec<Option<[f32; 3]>> = (0..self.points.len())
            .map(|q| {
                let p = point_rows.get(q).copied().flatten()?;
                let term = old.view_direction_term(p)?;
                carry_view_direction_term(
                    Some(term),
                    &old.stored_patch_frame(p)?,
                    &self.stored_patch_frame(q)?,
                    edit,
                )
            })
            .collect();
        self.view_direction_terms = terms.iter().any(Option::is_some).then_some(terms);
    }

    /// The terms as the two columns of a `.sfmr` file, one row per point: a
    /// point that is not fitted has coefficients of `0`. The coefficients are
    /// as held, not rounded to `float16`, which a write does.
    pub fn view_direction_term_columns(&self) -> ViewDirectionTermColumns {
        let term = |p: usize| self.view_direction_term(p);
        let n = self.points.len();
        ViewDirectionTermColumns {
            coefficients: Array2::from_shape_fn((n, 3), |(p, a)| term(p).map_or(0.0, |b| b[a])),
            status: Array1::from_shape_fn(n, |p| match term(p) {
                Some(_) => ViewDirectionStatus::Fitted.code(),
                None => ViewDirectionStatus::NotFitted.code(),
            }),
        }
    }
}

impl SfmrReconstruction {
    /// The figures the points' view-direction terms were fitted under, or
    /// `None` where no point has a term.
    pub fn view_direction_figures(&self) -> Option<&ViewDirectionTermFigures> {
        self.colour_model()
            .calibration()?
            .view_direction_term
            .as_ref()
            .filter(|_| self.point_set.has_view_direction_terms())
    }

    /// The colour model as the columns of a `.sfmr` file, whose calibration
    /// record states the figures of the view-direction terms exactly where
    /// some point has a term: an edit that drops the last term leaves the
    /// figures in the record held here.
    pub fn colour_model_columns(&self) -> ColourModelColumns {
        let mut columns = self.image_set.colour_model_in_step().to_columns();
        if let Some(record) = &mut columns.calibration {
            record.view_direction_term = self.view_direction_figures().copied();
        }
        columns
    }

    /// Whether a `.sfmr` file stores the same colour model and view-direction
    /// terms for this reconstruction as for `other`: whether their
    /// [`Self::colour_model_columns`] are equal, and so are their terms once
    /// both are brought to the form a write stores
    /// ([`ViewDirectionTermColumns::canonicalize`]).
    ///
    /// The coefficients are held as `f32` and stored as `float16`, so a fresh
    /// fit differs from the same fit read back from a file, and the two store
    /// the same.
    pub fn stores_same_colour_model(&self, other: &Self) -> bool {
        let terms = |recon: &Self| {
            let mut columns = recon.point_set.view_direction_term_columns();
            columns.canonicalize();
            columns
        };
        self.colour_model_columns() == other.colour_model_columns() && terms(self) == terms(other)
    }

    /// Replace the points' view-direction terms by `columns`, which the
    /// format's rules are checked for
    /// ([`validate_view_direction_terms`]) against this
    /// reconstruction's points, patch frames and the figures its colour
    /// model's calibration record holds. The value is left as it was where
    /// they are refused.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::Stored`] where the columns break a rule: another
    /// point count, a coefficient that is not finite as `float16`, a term on
    /// a point at infinity or without a patch frame, or terms where the
    /// colour model holds no figures for them.
    pub fn set_view_direction_terms(
        &mut self,
        columns: &ViewDirectionTermColumns,
    ) -> Result<(), ColourModelError> {
        let fitted = !columns.is_not_fitted();
        let mut stored = columns.clone();
        stored.canonicalize();
        let set = &self.point_set;
        let w: Vec<f64> = set.points.iter().map(|p| p.w).collect();
        let u = (set.patch_u_halfvec_xyz.as_ref()).map(|a| a.as_standard_layout());
        let v = (set.patch_v_halfvec_xyz.as_ref()).map(|a| a.as_standard_layout());
        let slices = |a: &'_ Option<ndarray::CowArray<'_, f32, ndarray::Ix2>>| {
            a.as_ref()
                .map(|a| a.as_slice().expect("standard layout").to_vec())
        };
        let (u, v) = (slices(&u), slices(&v));
        // Figures with no term under them say nothing, and are not stored.
        let figures = (self.colour_model().calibration())
            .and_then(|c| c.view_direction_term.as_ref())
            .filter(|_| fitted);
        validate_view_direction_terms(
            &stored,
            &ViewDirectionTermContext {
                w: &w,
                frame: u.as_deref().zip(v.as_deref()),
            },
            figures,
        )
        .map_err(|why| ColourModelError::Stored { why })?;
        self.point_set.view_direction_terms = fitted.then(|| {
            (columns.coefficients.outer_iter())
                .zip(&columns.status)
                .map(|(b, &code)| {
                    (code == ViewDirectionStatus::Fitted.code()).then(|| [b[0], b[1], b[2]])
                })
                .collect()
        });
        Ok(())
    }

    /// Drop the points' view-direction terms where the colour model holds no
    /// figures for them. A term belongs to the calibration it was fitted
    /// with, so every edit that replaces the colour model or leaves no
    /// calibrated image in it calls this.
    pub(crate) fn drop_view_direction_terms_without_figures(&mut self) {
        let has_figures = (self.colour_model().calibration())
            .is_some_and(|record| record.view_direction_term.is_some());
        if !has_figures {
            self.point_set.view_direction_terms = None;
        }
    }
}

/// What the tests of the edits give a reconstruction terms with and check
/// them by.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::reconstruction::colour_model::StoredColourModel;

    /// The figures [`with_test_view_direction_terms`] states.
    pub(crate) fn test_figures() -> ViewDirectionTermFigures {
        ViewDirectionTermFigures {
            leftover_stops: 0.0625,
            leftover_without_term_stops: 0.125,
            coefficient_spread_stops: 0.25,
            gain_noise_factor: 1.5,
            min_views: 5,
            point_count: 7,
        }
    }

    /// `recon`, which has patch frames, with a calibrated colour model that
    /// holds [`test_figures`] and a term, another for each point, on every
    /// finite point whose frame gives a normal.
    pub(crate) fn with_test_view_direction_terms(recon: &SfmrReconstruction) -> SfmrReconstruction {
        let model = StoredColourModel::for_tests(recon.image_count(), recon.camera_count())
            .with_view_direction_figures(Some(test_figures()))
            .unwrap();
        let mut out = recon.with_colour_model(model).unwrap();
        let set = &out.point_set;
        let mut columns = ViewDirectionTermColumns::not_fitted(set.points.len());
        for p in 0..set.points.len() {
            let frame = set.stored_patch_frame(p).expect("patch frames");
            if frame.w == 0.0 || !frame.has_patch_surface() {
                continue;
            }
            columns.status[p] = ViewDirectionStatus::Fitted.code();
            // Exact as `float16`.
            let x = (p % 64) as f32 / 256.0;
            for (a, b) in [0.5 + x, x - 0.25, 0.125 + x].into_iter().enumerate() {
                columns.coefficients[[p, a]] = b;
            }
        }
        out.set_view_direction_terms(&columns).unwrap();
        assert!(out.point_set.has_view_direction_terms());
        out
    }

    /// The demo's four points with frames whose `u`, `v` and normal are the
    /// world's axes, no keypoints, and hand-placed cameras that all look along
    /// `-z`.
    ///
    /// - Point 0 is at the origin with the term `[0.5, -0.25, 1]`, seen by
    ///   images 0 to 4 at `(0, 0, 2)`, `(0, 0, -2)`, `(3, 0, 4)`, `(0, 4, 3)`
    ///   and no pose. Image 1 is the one image not calibrated.
    /// - Point 1's term is fitted at zero; image 0 sees it.
    /// - Point 2 has no term; image 0 sees it.
    /// - Point 3 has a term; image 1, not calibrated, alone sees it.
    pub(crate) fn hand_placed_terms() -> SfmrReconstruction {
        let mut recon = SfmrReconstruction::demo_without_keypoints(4);
        let halfvec = |axis: usize| {
            Array2::from_shape_fn((4, 3), |(_, a)| if a == axis { 0.25_f32 } else { 0.0 })
        };
        recon.point_set.patch_u_halfvec_xyz = Some(halfvec(0));
        recon.point_set.patch_v_halfvec_xyz = Some(halfvec(1));
        recon.point_set.points[0].position = nalgebra::Point3::origin();
        let centres = [
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -2.0],
            [3.0, 0.0, 4.0],
            [0.0, 4.0, 3.0],
        ];
        for (image, centre) in recon.image_set.images.iter_mut().zip(centres) {
            image.quaternion_wxyz = nalgebra::UnitQuaternion::identity();
            image.translation_xyz = -Vector3::from(centre);
        }
        recon.image_set.images[4].translation_xyz = Vector3::repeat(f64::NAN);
        assert!(!recon.image_set.images[4].is_posed());
        let seen = [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (1, 0),
            (2, 0),
            (3, 1),
        ];
        for (row, (point, image)) in recon.point_set.tracks.iter_mut().zip(seen) {
            (row.point_index, row.image_index) = (point, image);
        }
        recon.point_set.observation_counts = vec![5, 1, 1, 1];
        recon.rebuild_derived_fields();
        let mut recon = with_test_view_direction_terms(&recon);
        let records = recon.colour_model().model().images();
        assert_eq!(
            [0, 1, 2, 3, 4].map(|i| records[i].calibrated),
            [true, false, true, true, true]
        );
        let mut columns = recon.point_set.view_direction_term_columns();
        columns.coefficients =
            ndarray::arr2(&[[0.5, -0.25, 1.0], [0.0; 3], [0.0; 3], [0.25, 0.25, 0.25]]);
        columns.status[2] = ViewDirectionStatus::NotFitted.code();
        recon.set_view_direction_terms(&columns).unwrap();
        recon
    }

    /// The brightness, in stops, point `p`'s term gives the unit direction
    /// `d` of the world, or `None` where the point has none.
    pub(crate) fn stops_from(set: &PointSet, p: usize, d: &Vector3<f64>) -> Option<f64> {
        let b = set.view_direction_term(p)?;
        let f = set.stored_patch_frame(p)?;
        let (u, v) = (
            Vector3::from(f.u.map(f64::from)).normalize(),
            Vector3::from(f.v.map(f64::from)).normalize(),
        );
        let n = u.cross(&v).normalize();
        Some(
            [u, v, n]
                .iter()
                .zip(b)
                .map(|(a, b)| a.dot(d) * f64::from(b))
                .sum(),
        )
    }

    /// Assert that an edit that keeps every point in its row left each
    /// point's term, those of [`with_test_view_direction_terms`], a point
    /// with none included, giving every direction the brightness it gave.
    pub(crate) fn assert_terms_kept_in_place(
        before: &SfmrReconstruction,
        after: &SfmrReconstruction,
    ) {
        let (old, new) = (&before.point_set, &after.point_set);
        assert_eq!(new.points.len(), old.points.len());
        assert!(old.has_view_direction_terms());
        for p in 0..old.points.len() {
            for d in [Vector3::x(), Vector3::y(), Vector3::z()] {
                match (stops_from(old, p, &d), stops_from(new, p, &d)) {
                    (Some(was), Some(is)) => {
                        assert!(
                            (was - is).abs() < 1e-6,
                            "point {p} from {d}: {was} and {is}"
                        )
                    }
                    (was, is) => assert_eq!(was, is, "point {p}"),
                }
            }
        }
        assert_eq!(
            after.view_direction_figures(),
            before.view_direction_figures()
        );
    }
}

#[cfg(test)]
mod tests;
