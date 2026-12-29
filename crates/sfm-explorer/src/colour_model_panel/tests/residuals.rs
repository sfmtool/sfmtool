// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The *Residuals* section: what it says before, during and after a run and
//! once the version has moved, and what its bins and ticks do.

use super::*;
use crate::background::panel::Bar;
use crate::click::Click;
use crate::colour_model_panel::residuals::{tick_ranges, CANCEL, COMPUTE};
use crate::colour_residuals::tests::{residuals_of, seven_views};

/// A tall panel over the calibrated scene, whose sections all fit in it.
fn fixture() -> Fixture {
    Fixture::sized(node(calibrated_demo().clone()), vec2(700.0, 1100.0))
}

/// [`fixture`] with `residuals` computed for the version on show.
fn computed(residuals: ColourResiduals) -> Fixture {
    let mut fixture = fixture();
    let version = fixture.node.history.current_version();
    fixture.latest = Some((version.document_serial, residuals));
    fixture
}

fn plain_click(fixture: &mut Fixture, at: egui::Pos2) -> ColourModelResponse {
    fixture.click(at, egui::Modifiers::default(), 1)
}

fn has(texts: &[String], text: &str) -> bool {
    texts.iter().any(|t| t == text)
}

#[test]
fn the_section_is_there_only_with_a_calibrated_image() {
    let texts = fixture().texts();
    for expected in ["Residuals", COMPUTE, "Not computed"] {
        assert!(has(&texts, expected), "{expected}: {texts:?}");
    }
    let mut none = Fixture::sized(node(SfmrReconstruction::demo(8)), vec2(700.0, 1100.0));
    none.latest = Some((
        none.node.history.current_version().document_serial,
        seven_views(),
    ));
    let texts = none.texts();
    for absent in ["Residuals", COMPUTE, "Level, stops"] {
        assert!(!has(&texts, absent), "{absent}: {texts:?}");
    }
}

/// The button is beside the heading and asks for a run, also over an answer;
/// where the residuals cannot be computed it is greyed and the section says
/// why.
#[test]
fn the_button_asks_for_a_run() {
    let mut shown = fixture();
    let (button, heading) = (shown.text_at(COMPUTE), shown.text_at("Residuals"));
    assert!((button.y - heading.y).abs() < 4.0 && button.x > heading.x);
    let response = plain_click(&mut shown, button);
    assert!(response.compute_residuals);
    assert!(!shown.frame(Vec::new()).1.compute_residuals);

    let mut again = computed(seven_views());
    let button = again.text_at(COMPUTE);
    assert!(plain_click(&mut again, button).compute_residuals);

    let mut refused = fixture();
    refused.refusal = Some("It stores no keypoints.".to_string());
    assert!(has(&refused.texts(), "It stores no keypoints."));
    let button = refused.text_at(COMPUTE);
    assert!(!plain_click(&mut refused, button).compute_residuals);
}

/// A run under way says how far along it is and is stopped by its *Cancel*;
/// the button is greyed meanwhile.
#[test]
fn a_run_under_way_shows_its_progress_and_a_cancel() {
    let mut shown = fixture();
    let phase = |phase: Option<&str>| Bar::Unmeasured {
        phase: phase.map(str::to_string),
    };
    for (bar, expected) in [
        (None, "Waiting to compute"),
        (Some(phase(None)), "Computing"),
        (
            Some(phase(Some("read colour residuals"))),
            "Computing \u{b7} read colour residuals",
        ),
        (
            Some(Bar::Measured {
                fraction: 0.344,
                count: Some("image 12/85".to_string()),
            }),
            "Computing \u{b7} 34% \u{b7} image 12/85",
        ),
    ] {
        shown.run = Some(RunUnderWay { task: 7, bar });
        let texts = shown.texts();
        assert!(has(&texts, expected), "{expected}: {texts:?}");
        assert!(!has(&texts, "Not computed"), "{texts:?}");
    }
    let button = shown.text_at(COMPUTE);
    assert!(!plain_click(&mut shown, button).compute_residuals);
    let cancel = shown.text_at(CANCEL);
    assert_eq!(plain_click(&mut shown, cancel).cancel_residuals, Some(7));
}

/// The residuals of another version are named as that version's and not drawn.
#[test]
fn residuals_of_another_version_are_named_and_not_drawn() {
    let mut shown = fixture();
    let of = node(calibrated_demo().clone())
        .history
        .current_version()
        .document_serial;
    shown.latest = Some((of, seven_views()));
    let at = shown.node.history.current_version().serial;
    let texts = shown.texts();
    let expected = format!("Computed for {of}; the reconstruction is at {at}");
    assert!(has(&texts, &expected), "{expected}: {texts:?}");
    assert!(has(&texts, COMPUTE));
    for absent in ["Level, stops", "Not computed"] {
        assert!(!has(&texts, absent), "{absent}: {texts:?}");
    }
}

#[test]
fn the_computed_section_counts_the_views_and_has_both_histograms() {
    let mut shown = computed(seven_views());
    let texts = shown.texts();
    for expected in [
        "6 of 7 views with a residual",
        "Level, stops",
        "Chroma, stops",
    ] {
        assert!(has(&texts, expected), "{expected}: {texts:?}");
    }
    assert!(!has(&texts, "Not computed"), "{texts:?}");
    for name in [
        "residual level \u{2212}0.4 to \u{2212}0.2 stops: 1 view",
        "residual level 0.0 to 0.2 stops: 2 views",
        "residual chroma 0.0 to 0.2 stops: 2 views",
        "residual chroma 0.6 to 0.8 stops: 1 view",
    ] {
        widget_at(&mut shown, &name.replace("0.0", "0"));
    }
    let at = shown.text_at("6 of 7 views with a residual");
    let painted = shown.hovered(at);
    let expected = "Without one: 1 with no photograph to read, or one of another size than its \
                    camera's.";
    assert!(has(&painted, expected), "{painted:?}");
}

/// A click on a bin gives the first of its views by value, both its point and
/// its image, and the click after it the next, wrapping round; the pointer
/// hovers the point the click would select.
#[test]
fn a_click_on_a_bin_steps_through_its_views() {
    let mut shown = computed(seven_views());
    let bin = widget_at(&mut shown, "residual level 0 to 0.2 stops");
    let hover = shown.frame(vec![egui::Event::PointerMoved(bin)]).1;
    assert_eq!((hover.hovered_point, hover.hovered_image), (Some(2), None));
    let painted = shown.hovered(bin);
    assert!(
        painted
            .iter()
            .any(|t| t.starts_with("Point #4, ") && t.contains("(3 views)")),
        "{painted:?}"
    );
    for expected in [(2, 1), (4, 1), (2, 1)] {
        let response = plain_click(&mut shown, bin);
        assert_eq!(response.select_view, Some(expected));
        assert_eq!(response.click, Click::Select);
        assert_eq!((response.select_point, response.select_image), (None, None));
        shown.points.selected = Some(expected.0);
        shown.highlight.selected = Some(expected.1);
    }
    let ctrl = shown.click(bin, egui::Modifiers::COMMAND, 1);
    assert_eq!(ctrl.click, Click::Toggle);
}

/// Two views of a track in one image are both reached by clicks on their bin.
#[test]
fn a_bin_steps_past_two_views_of_one_image() {
    let mut shown = computed(residuals_of(&[
        (0, 0, Some([0.1, 0.0])),
        (0, 0, Some([0.11, 0.0])),
        (1, 1, Some([0.12, 0.0])),
        (2, 2, Some([1.0, 0.5])),
    ]));
    let bin = widget_at(&mut shown, "residual level 0 to 0.5 stops: 3 views");
    for expected in [(0, 0), (0, 0), (1, 1), (0, 0)] {
        let response = plain_click(&mut shown, bin);
        assert_eq!(response.select_view, Some(expected));
        shown.points.selected = Some(expected.0);
        shown.highlight.selected = Some(expected.1);
    }
}

/// Under each histogram is a tick at each residual of the selected point,
/// which hovers and selects the image of its view, and a double-click enters
/// its camera view.
#[test]
fn a_tick_is_the_selected_point_s_view_in_one_image() {
    let mut shown = computed(seven_views());
    let names = |shown: &mut Fixture| -> Vec<String> {
        let all = widget_names(shown).into_iter();
        let mut names: Vec<_> = all
            .filter(|name| name.starts_with("residual level of "))
            .collect();
        names.sort();
        names
    };
    assert_eq!(names(&mut shown), Vec::<String>::new());
    shown.points.selected = Some(4);
    let image = |i: usize| image_name(&shown.node, i);
    let (first, last) = (image(0), image(2));
    let expected = [
        format!("residual level of {first}: \u{2212}0.100 stops"),
        format!("residual level of {}: +0.100 stops", image(1)),
        format!("residual level of {last}: +0.300 stops"),
    ];
    assert_eq!(names(&mut shown), expected);
    assert!(has(
        &shown.texts(),
        "Point #4: 3 of its 4 views have a residual"
    ));

    let tick = widget_at(&mut shown, &format!("residual level of {last}"));
    let bin = widget_at(&mut shown, "residual level 0.2 to 0.4 stops");
    assert!(
        (tick.x - bin.x).abs() < 20.0 && tick.y > bin.y,
        "{tick:?} {bin:?}"
    );
    let hover = shown.frame(vec![egui::Event::PointerMoved(tick)]).1;
    assert_eq!((hover.hovered_image, hover.hovered_point), (Some(2), None));
    let painted = shown.hovered(tick);
    for line in [
        "level   +0.300 \u{b1} 0.350",
        "chroma  0.700 \u{b1} 0.040",
        "Compared with the point's level over 3 views, this one among them.",
    ] {
        assert!(has(&painted, line), "{line}: {painted:?}");
    }
    let response = plain_click(&mut shown, tick);
    assert_eq!(
        (response.select_image, response.select_view),
        (Some(2), None)
    );
    assert_eq!(response.request_camera_view, None);
    let twice = shown.click(tick, egui::Modifiers::default(), 2);
    assert_eq!(twice.request_camera_view, Some(2));
    let twice = shown.click(tick, egui::Modifiers::COMMAND, 2);
    assert_eq!(
        (twice.click, twice.request_camera_view),
        (Click::Toggle, None)
    );
    let chroma = widget_at(&mut shown, &format!("residual chroma of {last}"));
    assert_eq!(plain_click(&mut shown, chroma).select_image, Some(2));
}

/// Each tick has a range of its own that holds it where there is room, and
/// ticks at one place are still each reached.
#[test]
fn the_ticks_ranges_do_not_overlap() {
    let ranges = tick_ranges(&[20.0, 30.0, 80.0], 0.0, 100.0);
    assert_eq!(ranges, [[14.0, 25.0], [25.0, 36.0], [74.0, 86.0]]);
    for xs in [vec![50.0; 9], vec![99.0; 9], vec![0.5; 90]] {
        let ranges = tick_ranges(&xs, 0.0, 100.0);
        assert_eq!(ranges.len(), xs.len());
        for pair in ranges.windows(2) {
            assert!(pair[0][1] <= pair[1][0] + 1e-3, "{ranges:?}");
        }
        let widest = (100.0 / xs.len() as f32).min(3.0);
        for [left, right] in ranges {
            assert!(left > -1e-3 && right < 100.0 + 1e-3);
            assert!(right - left > widest - 1e-2, "{left} {right}");
        }
    }
}
