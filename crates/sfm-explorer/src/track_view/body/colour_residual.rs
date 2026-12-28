// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What Track View says of a view's colour residual: the *Colour* column's
//! cell, its hover text and its order, and the words the marks of the
//! view-direction term's picture share with it.
//!
//! `specs/gui/track-view.md` § "The observation table" is the design, and
//! `specs/core/reconstruction/colour-residual.md` defines the residual. It is
//! read by the live evaluation and carried by the row's track-stage
//! measurement, as every other reading of the table is.

use sfmtool_core::bench::{Observation, StageKind, TrackMeasurement, Verdict};
use sfmtool_core::reconstruction::inconsistent_colour::{ColourResidual, NoColourResidualReason};

use super::term_picture::signed_stops;
use crate::bench::live::Evaluation;

/// The heading of the column.
pub(super) const COLOUR_HEADING: &str = "Colour";

/// The heading's hover text.
pub(super) const COLOUR_TIP: &str = "The colour residual: how much brighter this photograph \
    shows the patch than the reconstruction's colour model predicts from the track's views, in \
    stops, with the size expected of it in a view the model describes. A stop is a factor of \
    two in light.\n\n\
    level is the brightness, the mean over the three colour channels, positive where this view \
    is brighter than predicted. chroma is how far the channels depart from that mean, always \
    positive.\n\n\
    The rows that are in the track are what a view is compared with, so with few of them a \
    residual is smaller than the same error gives with many. Hover a cell for the channels and \
    the number of views.\n\n\
    No bar judges it. A - is a view with no residual, as every view is while the colour model \
    has no calibrated image; hover it for the reason. Track stage only.\n\n\
    Ordering by this column orders by the size of the level over its uncertainty.";

/// The *Colour* cell of one row.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ColourCell {
    /// The cell as printed: the level over the chroma, `+0.12 ± 0.07 level`
    /// over `0.03 ± 0.05 chroma`, or `-`.
    pub(crate) text: String,
    /// The hover text: the values per channel and the number of views, or why
    /// the view has no residual. `None` at the cluster stage and where the
    /// track could not be evaluated.
    pub(crate) hover: Option<String>,
}

/// The *Colour* cell of `observation` at `stage`, as the evaluation's state
/// lets it print.
pub(super) fn colour_cell(
    observation: &Observation,
    stage: StageKind,
    evaluation: &Evaluation,
) -> ColourCell {
    let no_reading = |hover| ColourCell {
        text: "-".to_string(),
        hover,
    };
    if stage != StageKind::Track || !shows_readings(evaluation) {
        return no_reading(None);
    }
    match (observation.track.as_ref()).and_then(|m| m.colour_residual) {
        None => no_reading(Some(
            "This view's colour has not been read yet.".to_string(),
        )),
        Some(Err(reason)) => no_reading(Some(format!(
            "No colour residual: {}.",
            no_residual_text(reason)
        ))),
        Some(Ok(residual)) => ColourCell {
            text: format!("{} level\n{} chroma", level(&residual), chroma(&residual)),
            hover: Some(residual_hover(&residual, observation.verdict)),
        },
    }
}

/// Whether the readings a track carries are shown while its evaluation stands
/// at `evaluation`: not where the track could not be evaluated.
pub(super) fn shows_readings(evaluation: &Evaluation) -> bool {
    !matches!(evaluation, Evaluation::Refused(_) | Evaluation::Failed(_))
}

/// What the column orders a row by: the size of its level over its
/// uncertainty.
pub(super) fn level_over_uncertainty(measurement: &TrackMeasurement) -> Option<f64> {
    let residual = measurement.colour_residual?.ok()?;
    Some(f64::from(residual.level_stops.abs()) / f64::from(residual.level_uncertainty_stops))
}

/// The level of `residual` with its uncertainty: `+0.12 ± 0.07`.
pub(super) fn level(residual: &ColourResidual) -> String {
    format!(
        "{} \u{b1} {:.2}",
        signed_stops(f64::from(residual.level_stops)),
        residual.level_uncertainty_stops
    )
}

/// The chroma of `residual` with its uncertainty: `0.03 ± 0.05`.
pub(super) fn chroma(residual: &ColourResidual) -> String {
    format!(
        "{:.2} \u{b1} {:.2}",
        residual.chroma_stops, residual.chroma_uncertainty_stops
    )
}

/// The hover text of a cell with a residual, of a row at `verdict`.
fn residual_hover(residual: &ColourResidual, verdict: Verdict) -> String {
    let [r, g, b] = residual.stops_rgb.map(|s| signed_stops(f64::from(s)));
    let views = residual.view_count;
    let against = match verdict {
        Verdict::In => format!(
            "Compared with the track's level over {views} views, this one among them, so at few \
             views it is smaller than the same error gives at many."
        ),
        Verdict::Out => format!(
            "Compared with the track's level over the {views} views that are in the track; this \
             one is out of it and is not among them."
        ),
    };
    format!(
        "What this view shows less what the colour model predicts for it, in stops, positive \
         where it is brighter, with the size expected of a view the model describes.\n\n\
         level {}\nchroma {}\nR {r}, G {g}, B {b}\n\n{against}",
        level(residual),
        chroma(residual)
    )
}

/// Why a view has no residual, to follow `No colour residual: `.
pub(super) fn no_residual_text(reason: NoColourResidualReason) -> &'static str {
    match reason {
        NoColourResidualReason::ImageNotCalibrated => {
            "this image is not calibrated in the colour model"
        }
        NoColourResidualReason::NoPhotograph => {
            "this image has no photograph to hand, or one that is not the size its camera says"
        }
        NoColourResidualReason::NoPatch => "the track has no patch to read the view through",
        NoColourResidualReason::TooFewCalibratedViews => {
            "fewer than two views of calibrated images are in the track, so there is nothing to \
             compare this one with"
        }
        NoColourResidualReason::NoTexelRead => {
            "no texel of the patch could be compared; each is off the photograph, clipped, \
             hidden from this camera or without light here, or is read by fewer than two of the \
             views in the track"
        }
    }
}
