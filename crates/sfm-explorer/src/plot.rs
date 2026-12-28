// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What the panels' hand-painted plots share: the Camera Intrinsics panel's
//! projection plot (`crate::intrinsics_detail::projection_plot`), the Colour
//! Model panel's camera curves (`crate::colour_model_panel::cameras`) and the
//! histograms ([`crate::histogram`]).
//!
//! All are drawn with [`egui::Painter`], since the crate has no plotting
//! dependency, so they share the palette, the linear map from data to screen,
//! the 1/2/5 ladder their axes walk and the small font their tick labels are
//! set in. The two plots of curves also share the frame with its gridlines,
//! the x axis, the zero line, the labelled rules and the line that is dotted
//! past where its curve was fitted. One copy of each keeps them reading alike
//! in every panel.

use egui::{Align2, Color32, FontId, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2};

/// Dash and gap of a dashed stroke: the projection plot's ideal map and the
/// histograms' two-standard-deviation bounds.
pub(crate) const DASH: (f32, f32) = (5.0, 4.0);

/// Font size of the rules' labels and the axes' tick labels.
pub(crate) const SMALL_FONT: f32 = 9.0;

/// Font size of the plots' titles and the extrapolated regions' labels.
pub(crate) const LABEL_FONT: f32 = 10.0;

/// Line height of a row of rule labels.
pub(crate) const LABEL_ROW: f32 = 13.0;

/// Rows of rule labels the upper plot holds before a label that fits on none
/// of them is left off, its rule still drawn.
const LABEL_ROWS: usize = 6;

/// Roughly how many ticks each axis aims for before the 1/2/5 ladder rounds
/// the step to something a person would have chosen.
const X_TICKS: usize = 8;
pub(crate) const Y_TICKS: usize = 4;

/// Headroom above the largest plotted value.
pub(crate) const Y_MARGIN: f64 = 1.06;

/// The palette, resolved per frame against the viewer's theme.
pub(crate) struct Palette {
    pub(crate) axis: Color32,
    pub(crate) grid: Color32,
    pub(crate) text: Color32,
    /// The camera's curve, and while a proposal is open the proposed camera's;
    /// a histogram's bars.
    pub(crate) model: Color32,
    /// The ideal map; a histogram's mean and its two-standard-deviation
    /// bounds.
    pub(crate) ideal: Color32,
    pub(crate) band: Color32,
    pub(crate) extrapolated_wash: Color32,
    pub(crate) extrapolated_rule: Color32,
    /// The current camera's curve while a proposal is open.
    pub(crate) current: Color32,
    pub(crate) current_band: Color32,
    pub(crate) current_wash: Color32,
    /// The proposed camera's extrapolated region.
    pub(crate) proposed_wash: Color32,
    /// Where the monotonicity constraint bound.
    pub(crate) monotone: Color32,
    /// The curves of the channels R, G and B.
    pub(crate) channels: [Color32; 3],
    /// The plate under each label: the panel's own colour, nearly opaque.
    pub(crate) plate: Color32,
}

impl Palette {
    pub(crate) fn resolve(visuals: &egui::Visuals) -> Self {
        if visuals.dark_mode {
            Self {
                axis: Color32::from_gray(110),
                grid: Color32::from_gray(58),
                text: visuals.text_color(),
                model: Color32::from_rgb(0x6c, 0xb6, 0xff),
                ideal: Color32::from_rgb(0xe0, 0xa8, 0x4c),
                band: Color32::from_rgba_unmultiplied(0x6c, 0xb6, 0xff, 44),
                extrapolated_wash: Color32::from_rgba_unmultiplied(0xff, 0x8a, 0x5c, 26),
                extrapolated_rule: Color32::from_rgb(0xff, 0x9d, 0x76),
                current: Color32::from_gray(205),
                current_band: Color32::from_rgba_unmultiplied(205, 205, 205, 40),
                current_wash: Color32::from_rgba_unmultiplied(205, 205, 205, 30),
                proposed_wash: Color32::from_rgba_unmultiplied(0x6c, 0xb6, 0xff, 22),
                monotone: Color32::from_rgb(0xd0, 0x8c, 0xff),
                channels: [
                    Color32::from_rgb(0xff, 0x7b, 0x72),
                    Color32::from_rgb(0x6f, 0xcf, 0x7c),
                    Color32::from_rgb(0x6c, 0xb6, 0xff),
                ],
                plate: plate(visuals),
            }
        } else {
            Self {
                axis: Color32::from_gray(120),
                grid: Color32::from_gray(206),
                text: visuals.text_color(),
                model: Color32::from_rgb(0x14, 0x5c, 0xb0),
                ideal: Color32::from_rgb(0x9a, 0x62, 0x00),
                band: Color32::from_rgba_unmultiplied(0x14, 0x5c, 0xb0, 40),
                extrapolated_wash: Color32::from_rgba_unmultiplied(0xc0, 0x4a, 0x10, 26),
                extrapolated_rule: Color32::from_rgb(0xa8, 0x40, 0x0c),
                current: Color32::from_gray(70),
                current_band: Color32::from_rgba_unmultiplied(70, 70, 70, 36),
                current_wash: Color32::from_rgba_unmultiplied(70, 70, 70, 26),
                proposed_wash: Color32::from_rgba_unmultiplied(0x14, 0x5c, 0xb0, 20),
                monotone: Color32::from_rgb(0x7a, 0x2c, 0xb0),
                channels: [
                    Color32::from_rgb(0xb8, 0x28, 0x28),
                    Color32::from_rgb(0x1f, 0x7a, 0x33),
                    Color32::from_rgb(0x14, 0x5c, 0xb0),
                ],
                plate: plate(visuals),
            }
        }
    }
}

/// The plate under the plots' labels: the panel's fill, nearly opaque.
fn plate(visuals: &egui::Visuals) -> Color32 {
    let fill = visuals.panel_fill;
    Color32::from_rgba_unmultiplied(fill.r(), fill.g(), fill.b(), 215)
}

/// One linear map from a data interval to a screen interval.
#[derive(Clone, Copy)]
pub(crate) struct Scale {
    pub(crate) lo: f64,
    pub(crate) hi: f64,
    pub(crate) screen_lo: f32,
    pub(crate) screen_hi: f32,
}

impl Scale {
    pub(crate) fn at(&self, value: f64) -> f32 {
        let t = if self.hi > self.lo {
            (value - self.lo) / (self.hi - self.lo)
        } else {
            0.5
        };
        self.screen_lo + (self.screen_hi - self.screen_lo) * t as f32
    }
}

/// The smallest 1, 2 or 5 times a power of ten that is at least `rough`, or
/// `None` for a `rough` that is not a positive finite number.
///
/// The 1/2/5 ladder rather than an even division so a step reads as a number
/// a person would have picked — 20°, not 18.8°.
pub(crate) fn ladder_step(rough: f64) -> Option<f64> {
    if !(rough.is_finite() && rough > 0.0) {
        return None;
    }
    let decade = 10.0_f64.powf(rough.log10().floor());
    Some(
        [1.0, 2.0, 5.0, 10.0]
            .into_iter()
            .map(|m| m * decade)
            .find(|s| *s >= rough * (1.0 - 1e-12))
            .unwrap_or(decade * 10.0),
    )
}

/// Round `span / count` up to the 1/2/5 ladder ([`ladder_step`]), and return
/// the multiples of that step that fall inside `[lo, hi]`.
pub(crate) fn ticks(lo: f64, hi: f64, count: usize) -> Vec<f64> {
    let span = hi - lo;
    if span <= 0.0 || span.is_nan() || count == 0 {
        return Vec::new();
    }
    let Some(step) = ladder_step(span / count as f64) else {
        return Vec::new();
    };
    let first = (lo / step).ceil() * step;
    let mut out = Vec::new();
    let mut value = first;
    while value <= hi + step * 1e-9 && out.len() <= count * 3 {
        out.push(value);
        value += step;
    }
    out
}

/// A y range over `values` that always includes zero, padded by the margin.
pub(crate) fn zero_including_scale(values: impl IntoIterator<Item = f64>, plot: &Rect) -> Scale {
    let mut lo = 0.0_f64;
    let mut hi = 0.0_f64;
    for value in values {
        if value.is_finite() {
            lo = lo.min(value);
            hi = hi.max(value);
        }
    }
    // A model with no distortion collapses to a point; give it a symmetric
    // range so the zero line lands in the middle rather than on a border.
    if hi - lo < 1e-9 {
        lo = -1.0;
        hi = 1.0;
    }
    let pad = (hi - lo) * (Y_MARGIN - 1.0);
    Scale {
        lo: lo - pad,
        hi: hi + pad,
        screen_lo: plot.bottom(),
        screen_hi: plot.top(),
    }
}

/// Border, horizontal gridlines with their labels, which `tick` words, and the
/// y-axis title.
pub(crate) fn draw_frame(
    painter: &egui::Painter,
    plot: &Rect,
    y: &Scale,
    palette: &Palette,
    title: &str,
    tick: &dyn Fn(f64) -> String,
) {
    painter.rect_stroke(
        *plot,
        0.0,
        Stroke::new(1.0, palette.axis),
        StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(plot.left(), plot.top() - 2.0),
        Align2::LEFT_BOTTOM,
        title,
        FontId::proportional(LABEL_FONT),
        palette.text,
    );

    for value in ticks(y.lo, y.hi, Y_TICKS) {
        let py = y.at(value);
        if py < plot.top() || py > plot.bottom() {
            continue;
        }
        painter.line_segment(
            [Pos2::new(plot.left(), py), Pos2::new(plot.right(), py)],
            Stroke::new(1.0, palette.grid),
        );
        painter.text(
            Pos2::new(plot.left() - 4.0, py),
            Align2::RIGHT_CENTER,
            tick(value),
            FontId::proportional(SMALL_FONT),
            palette.text,
        );
    }
}

/// The x axis `plots`, top to bottom, share: one ladder of ticks, gridded on
/// every plot and labelled once, by `tick`, under the lowest one.
///
/// A tick label that would run into the axis's own title, at the right end,
/// is left off; its gridline is still drawn.
pub(crate) fn draw_x_axis(
    painter: &egui::Painter,
    plots: &[Rect],
    x: &Scale,
    palette: &Palette,
    title: &str,
    tick: &dyn Fn(f64) -> String,
) {
    let Some(bottom) = plots.last() else { return };
    let font = FontId::proportional(SMALL_FONT);
    let title = painter.layout_no_wrap(title.to_string(), font.clone(), palette.text);
    let title_rect = Rect::from_min_size(
        Pos2::new(bottom.right() - title.size().x, bottom.bottom() + 2.0),
        title.size(),
    );
    for value in ticks(x.lo, x.hi, X_TICKS) {
        let px = x.at(value);
        if px < bottom.left() || px > bottom.right() {
            continue;
        }
        for plot in plots {
            painter.line_segment(
                [Pos2::new(px, plot.top()), Pos2::new(px, plot.bottom())],
                Stroke::new(1.0, palette.grid),
            );
        }
        let label = painter.layout_no_wrap(tick(value), font.clone(), palette.text);
        let at = Pos2::new(px - label.size().x / 2.0, bottom.bottom() + 2.0);
        if Rect::from_min_size(at, label.size()).intersects(title_rect.expand(3.0)) {
            continue;
        }
        painter.galley(at, label, palette.text);
    }
    painter.galley(title_rect.min, title, palette.text);
}

/// A plot's zero line: the thing it is read against.
pub(crate) fn draw_zero_line(painter: &egui::Painter, plot: &Rect, y: &Scale, palette: &Palette) {
    painter.with_clip_rect(*plot).line_segment(
        [
            Pos2::new(plot.left(), y.at(0.0)),
            Pos2::new(plot.right(), y.at(0.0)),
        ],
        Stroke::new(1.0, palette.axis),
    );
}

/// A polyline solid over its first `trusted` points and dotted after them,
/// the dotted half restarting on the last solid point so the two join.
pub(crate) fn solid_then_dotted(
    painter: &egui::Painter,
    points: &[Pos2],
    trusted: usize,
    color: Color32,
    width: f32,
) {
    let split = trusted.min(points.len());
    if split >= 2 {
        painter.add(Shape::line(
            points[..split].to_vec(),
            Stroke::new(width, color),
        ));
    }
    let tail = &points[split.saturating_sub(1)..];
    if tail.len() >= 2 {
        painter.extend(Shape::dotted_line(tail, color, 3.0, 1.0));
    }
}

/// A label of the plots, laid out and placed, waiting to be painted after the
/// curves so none of them runs over it.
pub(crate) struct PlotLabel {
    /// Its top-left corner.
    pub(crate) at: Pos2,
    pub(crate) galley: std::sync::Arc<egui::Galley>,
    pub(crate) color: Color32,
}

/// Paint the plots' labels over everything else in them, each on a plate of
/// the panel's own colour, so a curve that passes under a label does not cut
/// through its glyphs.
pub(crate) fn paint_labels(painter: &egui::Painter, labels: Vec<PlotLabel>, plate: Color32) {
    for label in labels {
        let rect = Rect::from_min_size(label.at, label.galley.size()).expand(1.5);
        painter.rect_filled(rect, 2.0, plate);
        painter.galley(label.at, label.galley, label.color);
    }
}

/// Where a label of `size` goes beside the rule at `px`: on the first of
/// [`LABEL_ROWS`] rows from `top` where it overlaps no label placed before it,
/// right of the rule unless that runs past `bounds`, then left of it. `None`
/// when no row has room.
fn place_label(
    placed: &mut Vec<Rect>,
    size: Vec2,
    px: f32,
    top: f32,
    bounds: (f32, f32),
) -> Option<Pos2> {
    let mut x0 = px + 3.0;
    if x0 + size.x > bounds.1 - 2.0 {
        x0 = px - 3.0 - size.x;
    }
    let x0 = x0.max(bounds.0 + 2.0);
    for row in 0..LABEL_ROWS {
        let at = Pos2::new(x0, top + row as f32 * LABEL_ROW);
        let rect = Rect::from_min_size(at, size);
        if placed
            .iter()
            .all(|other| !other.expand(2.0).intersects(rect))
        {
            placed.push(rect);
            return Some(at);
        }
    }
    None
}

/// A labelled vertical rule at a value of the x axis.
pub(crate) struct Rule {
    pub(crate) at: f64,
    pub(crate) label: String,
}

/// Draw the rules across every one of `plots`, and return their labels, placed
/// in the first plot from `label_top` down, for [`paint_labels`] to paint last.
pub(crate) fn draw_rules(
    painter: &egui::Painter,
    rules: &[Rule],
    plots: &[Rect],
    x: &Scale,
    palette: &Palette,
    label_top: f32,
) -> Vec<PlotLabel> {
    let Some(upper) = plots.first() else {
        return Vec::new();
    };
    let mut placed = Vec::new();
    let mut labels = Vec::new();
    for rule in rules {
        let px = x.at(rule.at);
        if px < upper.left() || px > upper.right() {
            continue;
        }
        for plot in plots {
            painter.extend(Shape::dashed_line(
                &[Pos2::new(px, plot.top()), Pos2::new(px, plot.bottom())],
                Stroke::new(1.0, palette.axis),
                3.0,
                3.0,
            ));
        }
        let galley = painter.layout_no_wrap(
            rule.label.clone(),
            FontId::proportional(SMALL_FONT),
            palette.text,
        );
        if let Some(at) = place_label(
            &mut placed,
            galley.size(),
            px,
            label_top,
            (upper.left(), upper.right()),
        ) {
            labels.push(PlotLabel {
                at,
                galley,
                color: palette.text,
            });
        }
    }
    labels
}

#[cfg(test)]
mod tests;
