// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The *Points* section of the Colour Model panel: how many points have a
//! view-direction term, the histogram of the terms' sizes, and the control
//! that lists the points in the Track Table, where many points are read.

use egui::RichText;

use super::figures::PointFigures;
use super::{ColourModelResponse, DECIMALS};
use crate::histogram::{self, Highlight, Histogram};

/// The control that sets the Track Table's query.
pub(super) const LIST_IN_TRACK_TABLE: &str = "List in Track Table";

/// The note under the histogram.
const SMALL_TERMS_NOTE: &str = "A point with few views has a small term partly because the fit \
                                draws its coefficients toward zero.";

/// What was clicked in the section in one frame.
#[derive(Debug, Default)]
pub(super) struct PointsClicked {
    /// The bin of the terms' sizes.
    pub(super) bin: Option<usize>,
    /// The bounds of *List in Track Table* ([`listed_bounds`]).
    pub(super) list: Option<[Option<f64>; 2]>,
}

/// The section, with the bins of the points `highlight` names marked and
/// `chosen` the bin last clicked.
pub(super) fn show_points(
    ui: &mut egui::Ui,
    figures: &PointFigures,
    highlight: Highlight,
    chosen: Option<usize>,
    response: &mut ColourModelResponse,
) -> PointsClicked {
    ui.label(format!(
        "{} with a view-direction term \u{b7} {} without",
        figures.with_term, figures.without_term
    ));
    if let Some((count, min_views)) = figures.too_few_views.filter(|&(count, _)| count > 0) {
        let has = if count == 1 { "has" } else { "have" };
        ui.label(format!(
            "{count} of those without {has} fewer than {min_views} views of calibrated images"
        ))
        .on_hover_text(format!(
            "The calibration fitted a term from at least {min_views} views. The other points \
             without one are at infinity, have no patch normal, are held or ranged by a \
             constraint, are seen from one direction only, had too little to compare in their \
             photographs, or were added or changed since the calibration."
        ));
    }
    let mut clicked = PointsClicked::default();
    let Some(sizes) = &figures.sizes else {
        return clicked;
    };
    ui.add(egui::Label::new(RichText::new("Size of the term, stops").small()).selectable(false))
        .on_hover_text(
            "The length of a point's three coefficients: the most its brightness can differ from \
         the light the term leaves, over all the directions it could be seen from.",
        );
    let width = ui.available_width().clamp(1.0, histogram::WIDTH);
    let labels = histogram::Labels {
        component: "view-direction term size",
        unit: "stops",
        items: ["point", "points"],
        per: "",
        selects: true,
        value: &|v| format!("{v:.DECIMALS$}"),
        name: &|point| format!("Point #{point}"),
    };
    let id = ui.scope_id().with("colour_model_term_sizes");
    let shown = histogram::show_histogram(ui, id, sizes, &labels, highlight, width);
    response.hovered_point = shown.hovered;
    if let Some((point, click)) = shown.select {
        response.select_point = Some(point);
        response.click = click;
        clicked.bin = sizes.bin_holding(point);
    }
    ui.label(RichText::new(SMALL_TERMS_NOTE).weak());
    let which = match chosen.map(|k| sizes.bins[k].len()) {
        Some(1) => "the 1 point of the bin last clicked".to_string(),
        Some(count) => format!("the {count} points of the bin last clicked"),
        None => "every point with a view-direction term".to_string(),
    };
    let list = ui.button(LIST_IN_TRACK_TABLE).on_hover_text(format!(
        "Set the Track Table to list {which}, the largest term first. This replaces the bounds \
         and the order it has."
    ));
    if list.clicked() {
        clicked.list = Some(listed_bounds(sizes, chosen));
    }
    clicked
}

/// The bounds on a term's size, both included, that keep the points of the bin
/// `chosen`, or every point with a term: a minimum of zero drops the points
/// that have no value.
fn listed_bounds(sizes: &Histogram, chosen: Option<usize>) -> [Option<f64>; 2] {
    chosen
        .and_then(|k| sizes.inclusive_bounds(k))
        .unwrap_or([Some(0.0), None])
}
