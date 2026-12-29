// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The *Residuals* section of the Colour Model panel: the button that computes
//! the colour residual of every view of every point, the run under way, and
//! the histograms of the levels and the chromas, each over a row of ticks at
//! the selected point's views.

use egui::{pos2, vec2, Rect, RichText, Sense, Stroke};

use sfmtool_core::reconstruction::inconsistent_colour::{ColourResidual, NoColourResidualReason};

use super::{image_name, ColourModelResponse, DECIMALS, HISTOGRAM_GAP, MIN_HISTOGRAM_WIDTH};
use crate::background::panel::Bar;
use crate::click::Click;
use crate::colour_residuals::{ColourResiduals, ResidualsState};
use crate::histogram::{self, Highlight, Histogram};
use crate::intrinsics_detail::format::signed;
use crate::plot::Palette;
use crate::scene::SceneNode;
use crate::widget_name::set_widget_name;

/// The button on the section's heading.
pub(super) const COMPUTE: &str = "Compute Residuals";
/// The button that stops the run under way.
pub(super) const CANCEL: &str = "Cancel";

/// What the section is of and what computing it reads.
const COMPUTE_TIP: &str = "Compute the colour residual of every view of every point: how much \
                           brighter the photograph shows the patch than the colour model predicts \
                           from the point's views. This reads every calibrated photograph and \
                           edits nothing.";
/// The hover text of the line naming the selected point's views.
const FEW_VIEWS_TIP: &str = "Each tick is one of these views. The views a view is compared with \
                             include the view itself, so with few of them its residual is smaller \
                             than the same error gives with many.";

/// The height of a row of ticks.
const TICKS_HEIGHT: f32 = 10.0;
/// The farthest from a tick, along the axis, that the pointer is on it.
const TICK_REACH: f32 = 6.0;
/// The width along the axis the pointer has for each tick, however close
/// their values are, where the row has the room.
const TICK_ROOM: f32 = 3.0;

/// One of the two histograms: what it is of and how its values read.
struct Quantity {
    heading: &'static str,
    tip: &'static str,
    /// The name of its bins' quantity.
    component: &'static str,
    value: fn(&ColourResidual) -> f32,
    text: fn(f64) -> String,
}

const QUANTITIES: [Quantity; 2] = [
    Quantity {
        heading: "Level, stops",
        tip: "The residual's mean over the three channels: positive where the photograph shows \
              the patch brighter than predicted.",
        component: "residual level",
        value: |residual| residual.level_stops,
        text: |v| signed(v, DECIMALS),
    },
    Quantity {
        heading: "Chroma, stops",
        tip: "How far the residual's three channels depart from its level: never negative.",
        component: "residual chroma",
        value: |residual| residual.chroma_stops,
        text: |v| format!("{v:.DECIMALS$}"),
    },
];

/// The section's button, at the right of its heading `heading`. It draws over
/// space the heading's line already has.
pub(super) fn show_button(
    ui: &mut egui::Ui,
    heading: Rect,
    state: &ResidualsState<'_>,
    response: &mut ColourModelResponse,
) {
    let room = Rect::from_min_max(
        pos2(heading.right() + 8.0, heading.top()),
        pos2(
            ui.max_rect().right().max(heading.right() + 9.0),
            heading.bottom(),
        ),
    );
    let layout = egui::Layout::left_to_right(egui::Align::Center);
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(room).layout(layout));
    let why_not = match (&state.refusal, &state.run) {
        (Some(why), _) => Some(why.as_str()),
        (None, Some(_)) => Some("The residuals of this version are being computed."),
        (None, None) => None,
    };
    let button = child
        .add_enabled(why_not.is_none(), egui::Button::new(COMPUTE).small())
        .on_hover_text(COMPUTE_TIP)
        .on_disabled_hover_text(why_not.unwrap_or_default());
    response.compute_residuals = button.clicked();
}

/// The section's body. `images` and `points` are the panel's selected and
/// hovered ones; `chosen` is the view last clicked in a bin.
pub(super) fn show_residuals(
    ui: &mut egui::Ui,
    node: &SceneNode,
    state: &ResidualsState<'_>,
    images: Highlight,
    points: Highlight,
    chosen: &mut Option<usize>,
    response: &mut ColourModelResponse,
) {
    if let Some(run) = &state.run {
        ui.horizontal(|ui| {
            ui.label(run_text(run.bar.as_ref()));
            let cancel = ui
                .small_button(CANCEL)
                .on_hover_text("Stop computing the residuals.");
            set_widget_name(&cancel, "Cancel computing the residuals");
            if cancel.clicked() {
                response.cancel_residuals = Some(run.task);
            }
        });
    }
    let version = node.history.current_version();
    let residuals = match state.latest {
        Some((of, residuals)) if of == version.document_serial => residuals,
        Some((of, _)) => {
            ui.label(format!(
                "Computed for {of}; the reconstruction is at {}",
                version.serial
            ));
            return;
        }
        None => {
            if let Some(why) = &state.refusal {
                ui.label(RichText::new(why).weak());
            } else if state.run.is_none() {
                ui.label(RichText::new("Not computed").weak())
                    .on_hover_text(COMPUTE_TIP);
            }
            return;
        }
    };
    show_counts(ui, residuals);
    let ticks = points
        .selected
        .map(|point| (point, residuals.of_point(point)));
    let of_selected = |image: Option<usize>| {
        let (point, _) = ticks.as_ref()?;
        residuals.view_of(*point, image?)
    };
    let named = |view: usize| {
        let view = residuals.views()[view];
        (view.point as usize, view.image as usize)
    };
    // A track can view one image twice, which the point and the image do not
    // tell apart, so the view last clicked stands for them while it is one.
    let selected = chosen
        .filter(|&view| {
            view < residuals.views().len()
                && (Some(named(view).0), Some(named(view).1)) == (points.selected, images.selected)
        })
        .or_else(|| of_selected(images.selected));
    let highlight = Highlight {
        selected,
        hovered: of_selected(images.hovered),
    };
    let name = |view: usize| {
        let (point, image) = named(view);
        let among = residuals.views()[view].residual.map_or(0, |r| r.view_count);
        format!(
            "Point #{point}, {} ({})",
            image_name(node, image),
            counted(among as usize, "view", "views")
        )
    };
    let side_by_side = (ui.available_width() - HISTOGRAM_GAP) / 2.0 >= MIN_HISTOGRAM_WIDTH;
    let room = if side_by_side {
        (ui.available_width() - HISTOGRAM_GAP) / 2.0
    } else {
        ui.available_width()
    };
    let width = room.clamp(1.0, histogram::WIDTH);
    let mut show = |ui: &mut egui::Ui, quantity: &Quantity, histogram: &Histogram| {
        ui.vertical(|ui| {
            ui.set_width(width);
            let heading = RichText::new(quantity.heading).small();
            ui.add(egui::Label::new(heading).selectable(false).extend())
                .on_hover_text(quantity.tip);
            let labels = histogram::Labels {
                component: quantity.component,
                unit: "stops",
                items: ["view", "views"],
                per: "",
                selects: true,
                value: &quantity.text,
                name: &name,
            };
            let id = ui.scope_id().with(("colour_residuals", quantity.component));
            let shown = histogram::show_histogram(ui, id, histogram, &labels, highlight, width);
            if let Some(view) = shown.hovered {
                response.hovered_point = Some(named(view).0);
            }
            if let Some((view, click)) = shown.select {
                response.select_view = Some(named(view));
                response.click = click;
                *chosen = Some(view);
            }
            if let Some((_, views)) = &ticks {
                show_ticks(
                    ui,
                    id.with("ticks"),
                    node,
                    residuals,
                    views.clone(),
                    (quantity, histogram),
                    highlight,
                    response,
                );
            }
        });
    };
    let [level, chroma] = [&residuals.level, &residuals.chroma];
    let (Some(level), Some(chroma)) = (level, chroma) else {
        return;
    };
    let mut both = |ui: &mut egui::Ui| {
        ui.spacing_mut().item_spacing.x = HISTOGRAM_GAP;
        show(ui, &QUANTITIES[0], level);
        show(ui, &QUANTITIES[1], chroma);
    };
    if side_by_side {
        ui.horizontal_top(both);
    } else {
        both(ui);
    }
    if let Some((point, views)) = ticks {
        let read = views
            .clone()
            .filter(|&view| residuals.views()[view].residual.is_ok())
            .count();
        let text = format!(
            "Point #{point}: {read} of its {} a residual",
            match views.len() {
                1 => "1 view has".to_string(),
                count => format!("{count} views have"),
            }
        );
        ui.label(text).on_hover_text(FEW_VIEWS_TIP);
    }
}

/// How many views have a residual, and how many have none for each reason.
fn show_counts(ui: &mut egui::Ui, residuals: &ColourResiduals) {
    let without = residuals.without_residual();
    let count = residuals.views().len();
    let label = ui.label(format!(
        "{} of {} with a residual",
        residuals.with_residual(),
        counted(count, "view", "views")
    ));
    if !without.is_empty() {
        let reasons: Vec<String> = (without.iter())
            .map(|&(reason, count)| format!("{count} {}", reason_text(reason)))
            .collect();
        label.on_hover_text(format!("Without one: {}.", reasons.join(", ")));
    }
}

/// Why a view has no residual, after the count of the views it holds of.
fn reason_text(reason: NoColourResidualReason) -> &'static str {
    match reason {
        NoColourResidualReason::ImageNotCalibrated => "of an image that is not calibrated",
        NoColourResidualReason::NoPhotograph => {
            "with no photograph to read, or one of another size than its camera's"
        }
        NoColourResidualReason::NoPatch => "of a point with no patch",
        NoColourResidualReason::TooFewCalibratedViews => {
            "of a point seen in fewer than two calibrated photographs"
        }
        NoColourResidualReason::NoTexelRead => "with no texel of the patch to compare",
    }
}

/// `1 view`, `5 views`.
fn counted(count: usize, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

/// Where a run stands: its share done and its count, its phase, or that it
/// waits for its queue.
fn run_text(bar: Option<&Bar>) -> String {
    let detail = match bar {
        None => return "Waiting to compute".to_string(),
        Some(Bar::Measured { fraction, count }) => {
            let share = format!("{:.0}%", 100.0 * fraction);
            count
                .iter()
                .fold(share, |text, count| format!("{text} \u{b7} {count}"))
        }
        Some(Bar::Unmeasured { phase: Some(phase) }) => phase.clone(),
        Some(Bar::Unmeasured { phase: None }) => return "Computing".to_string(),
    };
    format!("Computing \u{b7} {detail}")
}

/// Where the pointer is on each tick of `xs`, ascending, along a row from
/// `from` to `to`: each its own range, around its tick where the ticks leave
/// room, and never over another's.
pub(super) fn tick_ranges(xs: &[f32], from: f32, to: f32) -> Vec<[f32; 2]> {
    let room = TICK_ROOM.min((to - from) / xs.len().max(1) as f32);
    let mut middles: Vec<f32> = Vec::with_capacity(xs.len());
    for &x in xs {
        let least = middles.last().map_or(from + room / 2.0, |last| last + room);
        middles.push(x.max(least));
    }
    let mut most = to - room / 2.0;
    for middle in middles.iter_mut().rev() {
        *middle = middle.min(most);
        most = *middle - room;
    }
    (0..middles.len())
        .map(|k| {
            let between = |a: usize, b: usize| (middles[a] + middles[b]) / 2.0;
            let left = if k == 0 { from } else { between(k - 1, k) };
            let right = if k + 1 == middles.len() {
                to
            } else {
                between(k, k + 1)
            };
            [
                left.max(middles[k] - TICK_REACH),
                right.min(middles[k] + TICK_REACH),
            ]
        })
        .collect()
}

/// The row of ticks under a histogram: one at the value of each of the
/// selected point's `views` that has a residual. A tick is the point's view in
/// one image, and it hovers and selects that image as an image's row does.
#[allow(clippy::too_many_arguments)]
fn show_ticks(
    ui: &mut egui::Ui,
    id: egui::Id,
    node: &SceneNode,
    residuals: &ColourResiduals,
    views: std::ops::Range<usize>,
    (quantity, histogram): (&Quantity, &Histogram),
    highlight: Highlight,
    response: &mut ColourModelResponse,
) {
    let width = ui.available_width();
    let (row, _) = ui.allocate_exact_size(vec2(width, TICKS_HEIGHT), Sense::hover());
    let mut ticks: Vec<(f32, usize, ColourResidual)> = views
        .filter_map(|view| {
            let residual = residuals.views()[view].residual.ok()?;
            let value = f64::from((quantity.value)(&residual));
            let x = histogram.place_of(value, row.left(), row.right())?;
            Some((x, view, residual))
        })
        .collect();
    ticks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let xs: Vec<f32> = ticks.iter().map(|&(x, ..)| x).collect();
    let palette = Palette::resolve(ui.visuals());
    let ranges = tick_ranges(&xs, row.left(), row.right());
    for ((x, view, residual), [left, right]) in ticks.into_iter().zip(ranges) {
        let image = residuals.views()[view].image as usize;
        let name = image_name(node, image);
        let cell = Rect::from_x_y_ranges(left..=right, row.y_range());
        let tick = ui.interact(cell, id.with(view), Sense::click());
        let value = (quantity.text)(f64::from((quantity.value)(&residual)));
        let said = format!("{} of {name}: {value} stops", quantity.component);
        tick.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &said));
        if tick.hovered() {
            response.hovered_image = Some(image);
        }
        if tick.clicked() {
            response.select_image = Some(image);
            response.click = Click::now(ui);
        }
        // A Ctrl double-click is two Ctrl-clicks (G1).
        if tick.double_clicked() && !Click::now(ui).toggles() {
            response.request_camera_view = Some(image);
        }
        let marked = tick.hovered() || highlight.hovered == Some(view);
        let (colour, thickness) = if highlight.selected == Some(view) {
            (ui.visuals().strong_text_color(), 2.0)
        } else if marked {
            (palette.model, 2.0)
        } else {
            (palette.model.gamma_multiply(0.7), 1.0)
        };
        ui.painter().line_segment(
            [pos2(x, row.top() + 1.0), pos2(x, row.bottom() - 1.0)],
            Stroke::new(thickness, colour),
        );
        tick.on_hover_ui(|ui| {
            ui.label(name);
            let [level, chroma] = &QUANTITIES;
            for (quantity, uncertainty) in [
                (level, residual.level_uncertainty_stops),
                (chroma, residual.chroma_uncertainty_stops),
            ] {
                ui.monospace(format!(
                    "{:<6}  {} \u{b1} {uncertainty:.DECIMALS$}",
                    quantity.component.trim_start_matches("residual "),
                    (quantity.text)(f64::from((quantity.value)(&residual))),
                ));
            }
            ui.label(format!(
                "Compared with the point's level over {}, this one among them.",
                counted(residual.view_count as usize, "view", "views")
            ));
        });
    }
}
