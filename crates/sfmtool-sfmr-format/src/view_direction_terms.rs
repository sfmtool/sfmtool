// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The view-direction terms of a file's points: per point three coefficients
//! that say how the brightness of its patch varies with the direction it is
//! seen from, and whether they were fitted.
//!
//! They are the two per-point entries of the `colour_model/` section,
//! `point_view_direction_coefficients` and `point_view_direction_status`, in
//! every file from [`crate::VIEW_DIRECTION_TERM_FORMAT_VERSION`] on. The
//! figures they were fitted under are in the section's calibration record
//! ([`ViewDirectionTermFigures`]). A file older than the entries reads with
//! no point fitted. See `specs/formats/sfmr-file-format.md` § "The
//! view-direction term".

use ndarray::{Array1, Array2};

use crate::{point_has_patch_surface, ViewDirectionTermFigures};

/// Whether a point's view-direction term was fitted: the meaning behind a
/// `colour_model/point_view_direction_status` code.
///
/// The stored column is numeric and a file reads its codes through the
/// `point_view_direction_status_names` legend of
/// `colour_model/metadata.json`, as `image_status` is read through its legend
/// ([`crate::ColourImageStatus`]). A reader hands back the canonical
/// numbering this enum defines, and a writer states the canonical legend
/// ([`Self::NAMES`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ViewDirectionStatus {
    /// The point has no term: its coefficients are `0` and say nothing of its
    /// patch.
    NotFitted = 0,
    /// The point's coefficients were fitted, whether or not they differ from
    /// `0`.
    Fitted = 1,
}

impl ViewDirectionStatus {
    /// Every status this format defines, in canonical order: a status's
    /// position here is its [`Self::code`].
    pub const ALL: [ViewDirectionStatus; 2] = [Self::NotFitted, Self::Fitted];

    /// The canonical legend, one name per entry of [`Self::ALL`].
    pub const NAMES: [&'static str; 2] = ["not_fitted", "fitted"];

    /// The canonical code: `0` for [`Self::NotFitted`], `1` for
    /// [`Self::Fitted`].
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The legend name for this status.
    pub const fn name(self) -> &'static str {
        Self::NAMES[self.code() as usize]
    }

    /// The status a canonical code stands for, or `None` for a code the
    /// format does not define.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::NotFitted),
            1 => Some(Self::Fitted),
            _ => None,
        }
    }
}

/// The two per-point columns of the `colour_model/` section, `P` the point
/// count.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewDirectionTermColumns {
    /// `(P, 3)` coefficients per point along the unit vectors of its patch
    /// frame's `u` and `v` and along its outward normal, in stops: the patch
    /// is `b · d` stops brighter from the unit direction `d` than the light
    /// the term leaves. Finite; `0` for a point that is not fitted.
    ///
    /// On disk
    /// `colour_model/point_view_direction_coefficients.{P}.3.float16.zst`.
    /// The writer rounds each value to the nearest `float16` in place, so
    /// after a write the value holds what a reader gets back.
    pub coefficients: Array2<f32>,
    /// `(P,)` status per point in the canonical numbering of
    /// [`ViewDirectionStatus`].
    ///
    /// On disk `colour_model/point_view_direction_status.{P}.uint8.zst`,
    /// indexing the `point_view_direction_status_names` legend of
    /// `colour_model/metadata.json`.
    pub status: Array1<u8>,
}

impl ViewDirectionTermColumns {
    /// The columns of `point_count` points with no term: what a file older
    /// than [`crate::VIEW_DIRECTION_TERM_FORMAT_VERSION`] reads as.
    pub fn not_fitted(point_count: usize) -> Self {
        Self {
            coefficients: Array2::zeros((point_count, 3)),
            status: Array1::from_elem(point_count, ViewDirectionStatus::NotFitted.code()),
        }
    }

    /// Whether these are the columns of some number of points with no term:
    /// each column of its shape, every status not fitted and every
    /// coefficient `0`. Such columns of any point count say the same thing.
    pub fn is_not_fitted(&self) -> bool {
        self.coefficients.shape() == [self.status.len(), 3]
            && self
                .status
                .iter()
                .all(|&s| s == ViewDirectionStatus::NotFitted.code())
            && self.coefficients.iter().all(|&b| b == 0.0)
    }

    /// Bring every coefficient to the value and the one spelling a file
    /// stores: rounded to the nearest `float16`, and `-0` as `+0`. The writer
    /// calls it on the value it is handed.
    pub fn canonicalize(&mut self) {
        for b in &mut self.coefficients {
            // `-0 + 0` is `+0`, and every other number is itself.
            *b = crate::float16::round_to_float16(*b) + 0.0;
        }
    }
}

/// What [`validate_view_direction_terms`] reads beside the columns: the
/// points of the file, or of the in-memory value, they belong to.
#[derive(Debug, Clone, Copy)]
pub struct ViewDirectionTermContext<'a> {
    /// Each point's `w`.
    pub w: &'a [f64],
    /// The `(P, 3)` row-major patch frame `u` and `v`, or `None` without the
    /// patch frame.
    pub frame: Option<(&'a [f32], &'a [f32])>,
}

/// Check the view-direction terms against the rules of the format, or say
/// which one they break first.
///
/// The arrays are `(P, 3)` and `(P,)` for the `P` points of `context`; every
/// status is a code [`ViewDirectionStatus`] defines; every coefficient is
/// finite and not `-0`; a point that is not fitted has coefficients of `0`; a
/// fitted point is finite and has a patch frame that gives a normal
/// ([`point_has_patch_surface`]), since every view of a point at infinity has
/// one direction and a point without a frame has no axes to state the
/// coefficients along; and `figures`, the calibration record's
/// `view_direction_term`, is there exactly when some point is fitted. The
/// figures' own values are checked by [`crate::validate_colour_model`].
///
/// The writer, the reader and the verifier all route through this.
pub fn validate_view_direction_terms(
    columns: &ViewDirectionTermColumns,
    context: &ViewDirectionTermContext<'_>,
    figures: Option<&ViewDirectionTermFigures>,
) -> Result<(), String> {
    let points = context.w.len();
    if columns.coefficients.shape() != [points, 3] {
        return Err(format!(
            "colour_model/point_view_direction_coefficients has shape {:?}, not [{points}, 3]",
            columns.coefficients.shape()
        ));
    }
    if columns.status.len() != points {
        return Err(format!(
            "colour_model/point_view_direction_status has {} rows, not one for each of the \
             {points} points",
            columns.status.len()
        ));
    }
    let mut fitted = 0usize;
    for (p, &code) in columns.status.iter().enumerate() {
        let b = [0, 1, 2].map(|a| columns.coefficients[[p, a]]);
        if b.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "colour_model/point_view_direction_coefficients row {p} is not finite as \
                 float16: {b:?}"
            ));
        }
        if b.iter().any(|&v| v == 0.0 && v.is_sign_negative()) {
            return Err(format!(
                "colour_model/point_view_direction_coefficients row {p} holds -0; a file \
                 stores +0"
            ));
        }
        match ViewDirectionStatus::from_code(code) {
            None => {
                return Err(format!(
                    "colour_model/point_view_direction_status row {p} is {code}, past the {} \
                     names its legend gives",
                    ViewDirectionStatus::ALL.len()
                ))
            }
            Some(ViewDirectionStatus::NotFitted) if b != [0.0; 3] => {
                return Err(format!(
                    "point {p}'s view-direction term is not fitted and its coefficients are \
                     {b:?}; a term that is not fitted has coefficients of 0"
                ))
            }
            Some(ViewDirectionStatus::NotFitted) => {}
            Some(ViewDirectionStatus::Fitted) => {
                fitted += 1;
                if context.w[p] == 0.0 {
                    return Err(format!(
                        "point {p} is at infinity and its view-direction term is fitted; all \
                         its views have one direction, so it has no term"
                    ));
                }
                let row =
                    |a: &[f32]| Some([*a.get(3 * p)?, *a.get(3 * p + 1)?, *a.get(3 * p + 2)?]);
                let has_axes = (context.frame)
                    .and_then(|(u, v)| Some((row(u)?, row(v)?)))
                    .is_some_and(|(u, v)| point_has_patch_surface(u, v));
                if !has_axes {
                    return Err(format!(
                        "point {p} has no patch frame that gives a normal and its \
                         view-direction term is fitted; the coefficients have no axes to be \
                         stated along"
                    ));
                }
            }
        }
    }
    let what = "colour_model/metadata.json's calibration.view_direction_term";
    match (fitted, figures) {
        (0, Some(_)) => Err(format!(
            "{what} holds figures, but no point's view-direction term is fitted; it is null then"
        )),
        (1.., None) => Err(format!(
            "{fitted} points have a fitted view-direction term, but {what} holds no figures for \
             them; the calibration states the figures the terms were fitted under"
        )),
        _ => Ok(()),
    }
}
