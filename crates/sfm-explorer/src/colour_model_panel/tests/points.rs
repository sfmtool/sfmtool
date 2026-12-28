// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The *Points* section: its counts, the histogram of the terms' sizes, what a
//! click and the pointer over a bin do, and what *List in Track Table* asks
//! for.

use std::sync::Arc;

use sfmtool_core::EditedReconstruction;

use super::*;
use crate::colour_model_panel::figures::{point_figures, PointFigures};
use crate::colour_model_panel::points::LIST_IN_TRACK_TABLE;

/// Terms whose sizes are, in the order of the points, 0.1, 0.12, 0, 0.1 and
/// 1.2: two bins of half a stop hold points, `[2, 3, 7, 5]` in order of size
/// and `[9]`.
const TERMS: [(usize, [f32; 3]); 5] = [
    (3, [0.1, 0.0, 0.0]),
    (5, [0.0, 0.0, -0.12]),
    (2, [0.0, 0.0, 0.0]),
    (7, [0.0, 0.1, 0.0]),
    (9, [0.0, 0.72, 0.96]),
];

fn termed() -> SfmrReconstruction {
    with_direction_terms(calibrated_demo(), &TERMS)
}

fn figures_of(recon: SfmrReconstruction) -> PointFigures {
    point_figures(&EditedReconstruction::new(Arc::new(recon)))
}

/// The points of each bin that holds any.
fn binned(figures: &PointFigures) -> Vec<Vec<usize>> {
    let bins = &figures.sizes.as_ref().expect("terms").bins;
    let filled = bins.iter().filter(|bin| !bin.is_empty());
    filled
        .map(|bin| bin.iter().map(|&(point, _)| point).collect())
        .collect()
}

/// A tall panel over [`termed`], whose sections all fit in it.
fn fixture() -> Fixture {
    Fixture::sized(node(termed()), vec2(700.0, 900.0))
}

/// The middle of the bin of the terms' sizes whose name begins with `named`.
fn bin_at(fixture: &mut Fixture, named: &str) -> egui::Pos2 {
    fixture.ctx.enable_accesskit();
    let (output, _) = fixture.output(Vec::new());
    let update = output.platform_output.accesskit_update.as_ref();
    let nodes = &update.expect("AccessKit is on").nodes;
    let node = (nodes.iter())
        .find(|(_, node)| node.label().is_some_and(|label| label.starts_with(named)))
        .unwrap_or_else(|| panic!("no bin {named}"));
    let b = node.1.bounds().expect("a bin has a rectangle");
    pos2((b.x0 + b.x1) as f32 / 2.0, (b.y0 + b.y1) as f32 / 2.0)
}

const LOW_BIN: &str = "view-direction term size 0 to 0.5 stops: 4 points";
const HIGH_BIN: &str = "view-direction term size 1.0 to 1.5 stops: 1 point";

fn plain_click(fixture: &mut Fixture, at: egui::Pos2) -> ColourModelResponse {
    fixture.click(at, egui::Modifiers::default(), 1)
}

/// A term fitted at zero is a term. A deleted point is not counted, and the
/// points of the bins keep the indexes the version names them by.
#[test]
fn the_figures_count_the_live_points_and_bin_the_sizes() {
    let count = calibrated_demo().point_count();
    let mut edited = EditedReconstruction::new(Arc::new(termed()));
    let figures = point_figures(&edited);
    assert_eq!((figures.with_term, figures.without_term), (5, count - 5));
    assert_eq!(binned(&figures), [vec![2, 3, 7, 5], vec![9]]);
    let sizes = figures.sizes.unwrap();
    assert_eq!(sizes.edges, [0.0, 0.5, 1.0, 1.5], "no bin below zero");

    edited.delete_points(&[0, 3]).unwrap();
    let figures = point_figures(&edited);
    assert_eq!((figures.with_term, figures.without_term), (4, count - 6));
    assert_eq!(binned(&figures), [vec![2, 7, 5], vec![9]]);
}

/// With three of the five images calibrated no point has the four views a term
/// needs, so every point without one counts, but for the points that can have
/// none whatever their views: one at infinity here. Without the figures of a
/// fit the count is not known.
#[test]
fn the_points_with_too_few_calibrated_views_are_counted() {
    let mut recon = with_images_not_calibrated(&termed(), &[0, 1]);
    let without = recon.point_count() - TERMS.len();
    assert_eq!(figures_of(recon.clone()).too_few_views, Some((without, 4)));
    assert!(recon.point_set.points[0].w != 0.0);
    recon.point_set.points[0].w = 0.0;
    recon.rebuild_derived_fields();
    assert_eq!(
        figures_of(recon).too_few_views,
        Some((without - 1, 4)),
        "a point at infinity"
    );

    // With every image calibrated only the short tracks count.
    let recon = termed();
    let short = (0..recon.point_count())
        .filter(|&p| recon.point_set.view_direction_term(p).is_none())
        .filter(|&p| recon.observations_for_point(p).unwrap().len() < 4)
        .count();
    assert!(short > 0 && short < without, "{short}");
    assert_eq!(figures_of(recon).too_few_views, Some((short, 4)));

    let none = figures_of(calibrated_demo().clone());
    assert_eq!((none.with_term, none.too_few_views), (0, None));
    assert_eq!(none.sizes, None);
}

/// The section says how many points have a term and how many do not, why, and
/// what a small term can mean; with no term it has the counts alone.
#[test]
fn the_section_states_the_counts() {
    let mut shown = Fixture::sized(
        node(with_images_not_calibrated(&termed(), &[0, 1])),
        vec2(700.0, 900.0),
    );
    let without = calibrated_demo().point_count() - 5;
    let texts = shown.texts();
    for expected in [
        "Points".to_string(),
        format!("5 with a view-direction term \u{b7} {without} without"),
        format!("{without} of those without have fewer than 4 views of calibrated images"),
        "Size of the term, stops".to_string(),
        "A point with few views has a small term partly because the fit draws its coefficients \
         toward zero."
            .to_string(),
        LIST_IN_TRACK_TABLE.to_string(),
    ] {
        assert!(texts.contains(&expected), "{expected}: {texts:?}");
    }

    let mut none = Fixture::sized(node(calibrated_demo().clone()), vec2(700.0, 900.0));
    let texts = none.texts();
    let count = calibrated_demo().point_count();
    let expected = format!("0 with a view-direction term \u{b7} {count} without");
    assert!(texts.contains(&expected), "{texts:?}");
    for absent in ["Size of the term, stops", LIST_IN_TRACK_TABLE] {
        assert!(!texts.iter().any(|t| t == absent), "{absent}: {texts:?}");
    }
    assert!(!texts.iter().any(|t| t.contains("fewer than")), "{texts:?}");
}

/// Hovering a bin hovers the point a click selects, clicks step through the
/// bin's points in order of size and wrap round, a Ctrl-click says so, and the
/// pointer elsewhere in the section hovers no point (G1, G6).
#[test]
fn a_bins_clicks_step_through_its_points_in_order_of_size() {
    let mut fixture = fixture();
    let at = bin_at(&mut fixture, LOW_BIN);
    for expected in [2, 3, 7, 5, 2] {
        fixture.frame(vec![egui::Event::PointerMoved(at)]);
        let hovered = fixture.frame(Vec::new()).1;
        assert_eq!(hovered.hovered_point, Some(expected));
        assert_eq!((hovered.hovered_image, hovered.select_point), (None, None));
        let clicked = plain_click(&mut fixture, at);
        let selected = (clicked.select_point, clicked.click);
        assert_eq!(selected, (Some(expected), Click::Select));
        assert_eq!(clicked.select_image, None);
        fixture.points.selected = clicked.select_point;
    }
    // From a point of another bin, the first of this one.
    fixture.points.selected = Some(9);
    assert_eq!(plain_click(&mut fixture, at).select_point, Some(2));

    let ctrl = egui::Modifiers::CTRL | egui::Modifiers::COMMAND;
    let high = bin_at(&mut fixture, HIGH_BIN);
    let toggled = fixture.click(high, ctrl, 1);
    let selected = (toggled.select_point, toggled.click);
    assert_eq!(selected, (Some(9), Click::Toggle));

    let title = fixture.text_at("Size of the term, stops");
    fixture.frame(vec![egui::Event::PointerMoved(title)]);
    let elsewhere = fixture.frame(Vec::new()).1;
    assert_eq!(
        (elsewhere.hovered_point, elsewhere.has_pointer),
        (None, true)
    );
}

/// The bins of the selected and of the hovered point are marked.
#[test]
fn the_selected_and_the_hovered_points_bins_are_marked() {
    let mut fixture = fixture();
    fixture.ctx.enable_accesskit();
    fixture.points = Highlight {
        selected: Some(5),
        hovered: Some(9),
    };
    let (output, _) = fixture.output(Vec::new());
    let sizes = figures_of(termed()).sizes.unwrap();
    let marks = output_bin_marks(&output, &fixture.ctx, "view-direction term size ");
    assert_eq!(marks, expected_bin_marks(&sizes, 5, 9));
    assert!(marks[0].outlined && marks[1].brighter, "{marks:?}");
}

/// *List in Track Table* asks for every point with a term until a bin is
/// clicked, and then for the bin last clicked, until another version is on
/// show. It is a control: a click on it selects nothing (G10).
#[test]
fn the_list_is_of_the_bin_last_clicked() {
    let mut fixture = fixture();
    let list = |fixture: &mut Fixture| {
        let at = fixture.text_at(LIST_IN_TRACK_TABLE);
        let response = plain_click(fixture, at);
        assert_eq!((response.select_point, response.select_image), (None, None));
        fixture.panel.take_term_list()
    };
    let every_term = Some([Some(0.0), None]);
    assert_eq!(list(&mut fixture), every_term);
    assert_eq!(fixture.panel.take_term_list(), None, "taken once");

    for (bin, bounds) in [(LOW_BIN, [0.0, 0.5]), (HIGH_BIN, [1.0, 1.5])] {
        let at = bin_at(&mut fixture, bin);
        let clicked = plain_click(&mut fixture, at);
        assert_eq!(fixture.panel.take_term_list(), None);
        fixture.points.selected = clicked.select_point;
        assert_eq!(list(&mut fixture), Some(bounds.map(Some)), "{bin}");
    }

    fixture.node = node(termed());
    assert_eq!(list(&mut fixture), every_term, "another reconstruction");
}
