// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::install;
use crate::test_support::run_frame_headless;

/// Both themes the context can show have the rubber band off, since a change
/// of theme swaps the whole style.
#[test]
fn both_themes_have_no_rubber_band() {
    let ctx = egui::Context::default();
    install(&ctx);
    for theme in [egui::Theme::Dark, egui::Theme::Light] {
        assert!(
            !ctx.style_of(theme).spacing.scroll.kinetic.rubber_band,
            "{theme:?}"
        );
    }
}

/// A scroll area whose content is dragged down past its top, as a left drag
/// on Windows does once egui has seen a touch contact, stays at its top on
/// every frame of the drag rather than following the pointer past it.
#[test]
fn a_drag_past_the_top_of_a_scroll_area_stays_at_the_top() {
    let ctx = egui::Context::default();
    install(&ctx);
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(200.0, 200.0));
    let at = egui::pos2(100.0, 50.0);
    let mut overscrolls = Vec::new();
    let frame = |events: Vec<egui::Event>, overscrolls: &mut Vec<f32>| {
        let raw = egui::RawInput {
            screen_rect: Some(screen),
            events,
            ..Default::default()
        };
        run_frame_headless(&ctx, raw, |ui| {
            let output = egui::ScrollArea::vertical()
                .id_salt("rubber_band_test")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.allocate_exact_size(egui::vec2(100.0, 2000.0), egui::Sense::hover());
                });
            overscrolls.push(output.state.overscroll().y);
        });
    };
    // A touch contact makes egui take a drag on a scroll area's content as a
    // scroll, as it does for the viewer's left button on Windows.
    let touch = |phase| egui::Event::Touch {
        device_id: egui::TouchDeviceId(1),
        id: egui::TouchId(1),
        phase,
        pos: at,
        force: None,
    };
    frame(vec![touch(egui::TouchPhase::Start)], &mut overscrolls);
    frame(vec![touch(egui::TouchPhase::End)], &mut overscrolls);
    assert!(ctx.input(|i| i.has_touch_screen()));
    frame(
        vec![
            egui::Event::PointerMoved(at),
            egui::Event::PointerButton {
                pos: at,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ],
        &mut overscrolls,
    );
    overscrolls.clear();
    for step in 1..=6 {
        let to = at + egui::vec2(0.0, 20.0 * step as f32);
        frame(vec![egui::Event::PointerMoved(to)], &mut overscrolls);
    }
    assert!(ctx.dragged_id().is_some(), "the content is being dragged");
    assert!(
        overscrolls.iter().all(|&y| y == 0.0),
        "overscroll on each frame of the drag: {overscrolls:?}"
    );
}
