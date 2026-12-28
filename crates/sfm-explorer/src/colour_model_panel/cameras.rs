// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The *Cameras* section of the Colour Model panel: per camera, how it darkens
//! toward its corners in each channel and how it stores its highlights, drawn
//! as two plots with the painter code of [`crate::plot`].
//!
//! The curves are the stored model's own, evaluated by
//! [`CameraVignetting::log2_gains`] and [`CameraResponse::log2_gain`], which
//! keep each curve at its last value past where it was fitted. The plots draw
//! that part dotted, past a labelled rule, as the projection plot does its
//! extrapolated part.

use egui::{pos2, vec2, FontId, Pos2, Rect, RichText, Sense};
use sfmtool_core::reconstruction::colour_model::{
    CameraResponse, CameraVignetting, RESPONSE_START_LEVEL,
};

use super::figures::CameraFigures;
use super::{ColourModelResponse, DECIMALS, ROW_HEIGHT};
use crate::click::Click;
use crate::histogram::{decimals_for, edge_text};
use crate::intrinsics_detail::format::signed;
use crate::plot::{
    draw_frame, draw_rules, draw_x_axis, draw_zero_line, paint_labels, solid_then_dotted, ticks,
    zero_including_scale, Palette, Rule, Scale, LABEL_FONT, LABEL_ROW, Y_TICKS,
};
use crate::scene::SceneNode;

/// The height of the line that says whether a curve is kept.
const STATUS_HEIGHT: f32 = 14.0;
/// The height of the row above a plot that holds its y axis's title.
const TITLE_HEIGHT: f32 = 14.0;
/// The height of a plot, that of the projection plot's residual.
const PLOT_HEIGHT: f32 = 96.0;
/// The height of the x axis's tick labels under a plot.
const AXIS_HEIGHT: f32 = 16.0;
/// The height of one plot with its status line and its axis.
const CELL_HEIGHT: f32 = STATUS_HEIGHT + TITLE_HEIGHT + PLOT_HEIGHT + AXIS_HEIGHT;
/// The space between a camera's two plots.
const CELL_GAP: f32 = 8.0;
/// The narrowest the two plots are drawn side by side, and below which they
/// stand one above the other. The longest status line fits in it.
const MIN_CELL_WIDTH: f32 = 220.0;
/// The width left of a plot for its y axis's tick labels.
const LEFT_GUTTER: f32 = 36.0;
/// The width right of a plot, which holds the channels' names.
const RIGHT_GUTTER: f32 = 14.0;
/// The narrowest a plot is drawn.
const MIN_PLOT_WIDTH: f32 = 80.0;
/// The space left between two of the channels' names.
const NAME_SPACING: f32 = LABEL_FONT + 1.0;
/// The radii a vignetting curve is sampled at, from the centre to a corner, as
/// many as the angles of a radial profile.
const RADII: usize = 128;
/// The highest stored value.
const MAX_LEVEL: f32 = 255.0;

const CHANNELS: [&str; 3] = ["R", "G", "B"];

/// One curve or three, sampled: what a plot draws.
struct Curves {
    /// Where on the x axis the samples are, increasing.
    at: Vec<f32>,
    /// The value of each line at each of `at`, in stops.
    lines: Vec<Vec<f32>>,
    /// How many leading samples are inside the range the curve was fitted on.
    covered: usize,
}

impl Curves {
    /// Sample `lines` functions at `grid` and at `covered`, the end of the
    /// range they were fitted on, so that what is drawn solid ends there.
    fn sample<const N: usize>(
        mut grid: Vec<f32>,
        covered: f32,
        value: impl Fn(f32) -> [f32; N],
    ) -> Self {
        if grid.last().is_some_and(|&last| covered < last) {
            let position = grid.partition_point(|&x| x < covered);
            if grid[position] != covered {
                grid.insert(position, covered);
            }
        }
        let values: Vec<[f32; N]> = grid.iter().map(|&x| value(x)).collect();
        Self {
            lines: (0..N)
                .map(|line| values.iter().map(|v| v[line]).collect())
                .collect(),
            covered: grid.partition_point(|&x| x <= covered),
            at: grid,
        }
    }

    fn vignetting(vignetting: &CameraVignetting) -> Self {
        let last = (RADII - 1) as f32;
        let radii = (0..RADII).map(|i| i as f32 / last).collect();
        Self::sample(radii, vignetting.covered_radius, |r| {
            vignetting.log2_gains(r)
        })
    }

    fn response(response: &CameraResponse) -> Self {
        let levels = (0..=u8::MAX).map(f32::from).collect();
        Self::sample(levels, response.covered_level, |m| [response.log2_gain(m)])
    }
}

/// What one plot shows.
struct Plot<'a> {
    /// The line above it: whether the curve is kept, and up to where it was
    /// fitted.
    status: String,
    /// What the pointer over that line reads.
    hover: String,
    /// The curve, or `None` for one that is not kept.
    curves: Option<Curves>,
    /// The names of the lines, written at their ends; empty for a plot of one.
    names: &'a [&'a str],
    /// Where the curve starts, for one that is zero up to there.
    start: Option<Rule>,
    /// The end of the range the curve was fitted on.
    covered: Rule,
    x_max: f64,
    x_title: &'a str,
}

/// The section: a block per camera, of its title and its two plots. Only the
/// blocks on screen are drawn, since a reconstruction can have a camera for
/// every image.
pub(super) fn show_cameras(
    ui: &mut egui::Ui,
    node: &SceneNode,
    cameras: &[CameraFigures],
    selected: Option<usize>,
    response: &mut ColourModelResponse,
) {
    let width = ui.available_width();
    let half = (width - CELL_GAP) / 2.0;
    let side_by_side = half >= MIN_CELL_WIDTH;
    let (cell_width, step) = if side_by_side {
        (half, vec2(half + CELL_GAP, 0.0))
    } else {
        (width, vec2(0.0, CELL_HEIGHT))
    };
    // egui gives a pointer this near a button, and on no other one, to the
    // button, so a status line any nearer to the title would act as the title.
    let title_gap = ui.style().interaction.interact_radius + 1.0;
    let height = ROW_HEIGHT + title_gap + CELL_HEIGHT + step.y;
    for (index, figures) in cameras.iter().enumerate() {
        let (block, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());
        if !ui.is_rect_visible(block) {
            continue;
        }
        let title = Rect::from_min_size(block.min, vec2(width, ROW_HEIGHT));
        show_title(ui, title, node, index, selected == Some(index), response);
        let first = Rect::from_min_size(
            pos2(block.left(), title.bottom() + title_gap),
            vec2(cell_width, CELL_HEIGHT),
        );
        show_plot(ui, first, vignetting_plot(figures));
        show_plot(ui, first.translate(step), response_plot(figures));
    }
}

/// A block's title, `Camera #0 · SFMTOOL_FISHEYE`: the camera, which a click
/// selects and a double-click frames the images of (G1, G2).
fn show_title(
    ui: &mut egui::Ui,
    rect: Rect,
    node: &SceneNode,
    index: usize,
    selected: bool,
    response: &mut ColourModelResponse,
) {
    let mut ui = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(("colour_model_camera", index))
            .max_rect(rect),
    );
    let text = match node.recon().image_set.cameras.get(index) {
        Some(camera) => format!("Camera #{index} \u{b7} {}", camera.model.model_name()),
        None => format!("Camera #{index}"),
    };
    let title = ui
        .add(egui::Button::selectable(selected, text).truncate())
        .on_hover_text("Click to select it, double-click to frame its images in the 3D view.");
    if title.clicked() {
        response.select_camera = Some(index);
        response.click = Click::now(&ui);
    }
    // A Ctrl double-click is two Ctrl-clicks (G1).
    if title.double_clicked() && !Click::now(&ui).toggles() {
        response.zoom_to_camera = Some(index);
    }
}

fn vignetting_plot(figures: &CameraFigures) -> Plot<'static> {
    let vignetting = &figures.vignetting;
    let radius = vignetting.covered_radius;
    let what = "How many stops brighter or darker the camera makes each channel, by the distance \
                from the image centre: 0 at the centre and 1 at a corner.";
    let (status, hover) = if figures.vignetting_kept() {
        let [r, g, b] = vignetting
            .log2_gains(radius)
            .map(|v| signed(f64::from(v), DECIMALS));
        (
            format!("Vignetting: kept, to radius {radius:.2}"),
            format!(
                "{what}\n\nAt radius {radius:.2}, the covered radius: R {r}, G {g}, B {b} stops. \
                 Past it the model keeps each channel at that value, since almost no \
                 observation reaches that far."
            ),
        )
    } else {
        (
            "Vignetting: not kept".to_string(),
            format!("{what}\n\nThe model holds no vignetting for this camera."),
        )
    };
    Plot {
        status,
        hover,
        curves: figures
            .vignetting_kept()
            .then(|| Curves::vignetting(vignetting)),
        names: &CHANNELS,
        start: None,
        covered: Rule {
            at: f64::from(radius),
            label: format!("covered {radius:.2}"),
        },
        x_max: 1.0,
        x_title: "radius",
    }
}

fn response_plot(figures: &CameraFigures) -> Plot<'static> {
    let response = &figures.response;
    let level = response.covered_level;
    let what = "How many stops brighter a pixel's stored value reads than the light the camera \
                recorded, by the largest of the pixel's three stored values. It is the same for \
                the three channels.";
    let (status, hover) = if response.calibrated {
        let gain = signed(f64::from(response.log2_gain(level)), DECIMALS);
        (
            format!("Response: calibrated, to stored level {level:.0}"),
            format!(
                "{what}\n\nAt {level:.0}, the covered level: {gain} stops. Past it the model \
                 keeps that value, since almost no observation is that bright."
            ),
        )
    } else {
        (
            "Response: not calibrated".to_string(),
            format!("{what}\n\nThe model takes this camera to store light by the sRGB curve."),
        )
    };
    Plot {
        status,
        hover,
        curves: response.calibrated.then(|| Curves::response(response)),
        names: &[],
        start: Some(Rule {
            at: f64::from(RESPONSE_START_LEVEL),
            label: format!("start {RESPONSE_START_LEVEL:.0}"),
        }),
        covered: Rule {
            at: f64::from(level),
            label: format!("covered {level:.0}"),
        },
        x_max: f64::from(MAX_LEVEL),
        x_title: "stored value",
    }
}

/// One plot in `cell`, under its status line. A curve that is not kept is the
/// zero line alone, with no rule, since it has no part that was fitted.
fn show_plot(ui: &mut egui::Ui, cell: Rect, shown: Plot<'_>) {
    let status = Rect::from_min_size(cell.min, vec2(cell.width(), STATUS_HEIGHT));
    ui.new_child(egui::UiBuilder::new().max_rect(status))
        .add(
            egui::Label::new(RichText::new(shown.status).small())
                .selectable(false)
                .truncate(),
        )
        .on_hover_text(shown.hover);

    let left = cell.left() + LEFT_GUTTER;
    let right = (cell.right() - RIGHT_GUTTER).max(left + MIN_PLOT_WIDTH);
    let top = status.bottom() + TITLE_HEIGHT;
    let plot = Rect::from_min_max(pos2(left, top), pos2(right, top + PLOT_HEIGHT));
    let palette = Palette::resolve(ui.visuals());
    let painter = ui.painter();
    let lines = shown.curves.iter().flat_map(|curves| &curves.lines);
    let y = zero_including_scale(lines.flatten().map(|&v| f64::from(v)), &plot);
    let x = Scale {
        lo: 0.0,
        hi: shown.x_max,
        screen_lo: plot.left(),
        screen_hi: plot.right(),
    };
    // Gains of a hundredth of a stop are as likely as gains of a stop, so the
    // decimals follow the step between two ticks.
    let marks = ticks(y.lo, y.hi, Y_TICKS);
    let decimals = decimals_for(marks.windows(2).map(|w| w[1] - w[0]).fold(1.0, f64::min));
    draw_frame(painter, &plot, &y, &palette, "stops", &|value| {
        edge_text(value, decimals)
    });
    let x_decimals = usize::from(shown.x_max <= 1.0);
    draw_x_axis(painter, &[plot], &x, &palette, shown.x_title, &|value| {
        edge_text(value, x_decimals)
    });
    draw_zero_line(painter, &plot, &y, &palette);
    let Some(curves) = shown.curves else { return };

    // Each rule's name stands at the edge of the plot the curves are away from
    // there: at the end of their range they have left zero, and at the start
    // they are on it.
    let ends = |k: usize| curves.lines.iter().map(move |line| line[k]);
    let covered_sum: f32 = ends(curves.covered.max(1) - 1).sum();
    let (above, below) = (plot.top() + 3.0, plot.bottom() - LABEL_ROW);
    let (covered_top, start_top) = if covered_sum <= 0.0 {
        (above, below)
    } else {
        (below, above)
    };
    let rule = |rule: &Rule, top: f32| {
        let rules = std::slice::from_ref(rule);
        draw_rules(painter, rules, &[plot], &x, &palette, top)
    };
    let mut labels = rule(&shown.covered, covered_top);
    labels.extend(shown.start.iter().flat_map(|start| rule(start, start_top)));
    let clipped = painter.with_clip_rect(plot);
    let color = |line: usize| match shown.names {
        [] => palette.model,
        _ => palette.channels[line],
    };
    for (line, values) in curves.lines.iter().enumerate() {
        let points: Vec<Pos2> = curves
            .at
            .iter()
            .zip(values)
            .map(|(&at, &value)| pos2(x.at(f64::from(at)), y.at(f64::from(value))))
            .collect();
        solid_then_dotted(&clipped, &points, curves.covered, color(line), 1.8);
    }
    paint_labels(painter, labels, palette.plate);
    if !shown.names.is_empty() {
        let at: Vec<f32> = ends(curves.at.len() - 1)
            .map(|value| y.at(f64::from(value)))
            .collect();
        let placed = spread(&at, NAME_SPACING, plot.top(), plot.bottom());
        for ((line, name), at) in shown.names.iter().enumerate().zip(placed) {
            painter.text(
                pos2(plot.right() + 3.0, at),
                egui::Align2::LEFT_CENTER,
                name,
                FontId::proportional(LABEL_FONT),
                color(line),
            );
        }
    }
}

/// `at`, the heights of some labels, moved apart until each is at least
/// `spacing` from the next and all are between `top` and `bottom`, in the
/// order they were in; equal heights keep the order of `at`.
fn spread(at: &[f32], spacing: f32, top: f32, bottom: f32) -> Vec<f32> {
    let mut order: Vec<usize> = (0..at.len()).collect();
    order.sort_by(|&a, &b| at[a].total_cmp(&at[b]));
    let mut out = at.to_vec();
    // About the middle one, so a group of equal heights stays centred on it.
    let middle = order.len() / 2;
    for k in middle + 1..order.len() {
        out[order[k]] = out[order[k]].max(out[order[k - 1]] + spacing);
    }
    for k in (0..middle).rev() {
        out[order[k]] = out[order[k]].min(out[order[k + 1]] - spacing);
    }
    let mut least = top;
    for &k in &order {
        out[k] = out[k].max(least);
        least = out[k] + spacing;
    }
    let mut most = bottom;
    for &k in order.iter().rev() {
        out[k] = out[k].min(most);
        most = out[k] - spacing;
    }
    out
}

#[cfg(test)]
mod tests;
