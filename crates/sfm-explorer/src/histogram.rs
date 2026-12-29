// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The small histogram the viewer's panels draw: how a set of items' values of
//! one quantity are spread. Each `per image` row of the Camera Intrinsics
//! panel's parameter table has one ([`crate::intrinsics_detail`]), and the
//! Colour Model panel has one for each offset of the images
//! ([`crate::colour_model_panel`]). The measurement scale dialog
//! ([`crate::measurement_scale_prompt`]) draws its measurements' deviations
//! from their median with the same painter and bin width, its bins centred on
//! the median.
//!
//! [`Histogram`] is the arithmetic, shared with MCP `get_camera_intrinsics`
//! and `get_colour_model`, which report the same bins; [`show_histogram`]
//! paints one and turns a pointer over a bin into a tooltip, a hovered item
//! and a selection. Like the projection plot it is hand-painted
//! ([`crate::plot`]): the crate has no plotting dependency.
//!
//! # The bins
//!
//! A histogram of `n` values aims for `⌈√n⌉` bins, at least
//! [`MIN_BINS`] and at most [`MAX_BINS`], and rounds the width that gives,
//! the spread of the values over that count, to the nearest step of the 1/2/5
//! ladder the axes walk ([`nearest_step`]), so every edge is a
//! multiple of a round step in the unit the row shows. Nearest rather than up,
//! since rounding a width of 2.1 up to 5 would leave 17 images in four bins.
//! The bins then run from the step below the smaller of the
//! smallest value and the lower two-standard-deviation bound to the step past
//! the larger of the largest value and the upper bound, so both bounds and
//! every value are on the axis. A bin holds the values from its lower edge up
//! to, and not including, its upper edge. Values that are all equal, a single
//! image's among them, make one bin centred on the value, as wide as the
//! smallest ladder step of at least a fifth of it, or one unit wide for a
//! value of zero.
//!
//! Over [`WHOLE_RANGE_MAX_COUNT`] values the bin count is at its limit, and one
//! far value would put nearly every other in one bin. Such a population is
//! binned over its 1st to 99th percentile, the two bounds left out of the
//! range, and the values past either end of those bins are counted in one
//! **end bin** ([`Histogram::ends`]), drawn as wide as the others and marked
//! `<` or `>` under the axis.

use egui::{FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use sfmtool_core::numeric::quantile_of_sorted;
use sfmtool_core::reconstruction::image_adjustment_statistics::ComponentStatistics;

use crate::click::Click;
use crate::plot::{ladder_step, ticks, Palette, Scale, DASH, SMALL_FONT};

#[cfg(test)]
mod tests;

/// The fewest bins a histogram of distinct values aims for.
pub(crate) const MIN_BINS: usize = 2;
/// The most bins a histogram aims for, however many items it is over.
pub(crate) const MAX_BINS: usize = 20;
/// The most values binned over their whole range: the count at which `⌈√n⌉`
/// reaches [`MAX_BINS`].
pub(crate) const WHOLE_RANGE_MAX_COUNT: usize = MAX_BINS * MAX_BINS;
/// The quantiles a larger population is binned between.
const BINNED_QUANTILES: [f64; 2] = [0.01, 0.99];

/// Width of a histogram in a panel, or the space's width where that is
/// narrower.
pub(crate) const WIDTH: f32 = 180.0;
/// Height of the bars' area.
const BARS_HEIGHT: f32 = 28.0;
/// Height of the axis's tick labels under the bars.
const AXIS_HEIGHT: f32 = 12.0;
/// The whole histogram's height.
pub(crate) const HEIGHT: f32 = BARS_HEIGHT + AXIS_HEIGHT;
/// The most items a bin's tooltip lists before it says how many more there
/// are.
const LISTED: usize = 12;

/// One quantity's values over a set of items, binned, in the unit the panel
/// shows them in.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Histogram {
    /// The bin edges, ascending, one more than there are bins.
    pub(crate) edges: Vec<f64>,
    /// Each bin's items, as an item's index and its value, ordered by value
    /// and then by index.
    pub(crate) bins: Vec<Vec<(usize, f64)>>,
    /// Whether the first bin, and whether the last, is an end bin: one that
    /// holds every value past that end of the other bins, and may span many of
    /// their widths. Where one is, there is at least one bin that is not.
    pub(crate) ends: [bool; 2],
    /// The mean, drawn as the solid line.
    pub(crate) mean: f64,
    /// The values two standard deviations either side of the mean, drawn as
    /// the dashed lines. One that is not finite is not drawn and does not
    /// lengthen the axis.
    pub(crate) two_sd: [f64; 2],
}

impl Histogram {
    /// The histogram of `values`, each an image index and its value in the
    /// unit the file stores, shown `scale` times larger, with the mean and
    /// the two-standard-deviation bounds of `statistics`.
    ///
    /// `log_space` is the focal's case: `statistics` were taken over
    /// `ln(1 + s)`, so the mean is already the geometric one and the bounds
    /// are `exp(mean ln(1 + s) ± 2 sd) − 1`, which mark the same images as
    /// past two standard deviations as the row's count does.
    pub(crate) fn of_component(
        values: impl IntoIterator<Item = (usize, f64)>,
        statistics: &ComponentStatistics,
        scale: f64,
        log_space: bool,
    ) -> Self {
        let mean = scale * statistics.mean;
        let two_sd = if log_space {
            let centre = statistics.mean.ln_1p();
            [-1.0, 1.0].map(|side| scale * (centre + side * 2.0 * statistics.std).exp_m1())
        } else {
            [-1.0, 1.0].map(|side| mean + side * 2.0 * scale * statistics.std)
        };
        let values: Vec<(usize, f64)> = values
            .into_iter()
            .map(|(image, value)| (image, scale * value))
            .collect();
        Self::new(values, mean, two_sd)
    }

    /// The histogram of `values` in the unit shown, with its marks.
    ///
    /// A value that is not finite is in no bin.
    pub(crate) fn new(mut values: Vec<(usize, f64)>, mean: f64, two_sd: [f64; 2]) -> Self {
        values.retain(|(_, v)| v.is_finite());
        values.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let plain: Vec<f64> = values.iter().map(|(_, v)| *v).collect();
        let (edges, ends) =
            end_bin_edges(&plain).unwrap_or_else(|| (bin_edges(&plain, two_sd), [false; 2]));
        let step = edges
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .fold(f64::INFINITY, f64::min);
        let mut bins = vec![Vec::new(); edges.len().saturating_sub(1)];
        for (item, value) in values {
            if let Some(k) = bin_of(&edges, step, value) {
                bins[k].push((item, value));
            }
        }
        Self {
            edges,
            bins,
            ends,
            mean,
            two_sd,
        }
    }

    /// The edges of the bins that are not end bins.
    fn inner_edges(&self) -> &[f64] {
        let [below, above] = self.ends.map(usize::from);
        let last = self.edges.len().saturating_sub(above);
        self.edges.get(below..last).unwrap_or(&[])
    }

    /// The edges the bins are drawn at: an end bin as wide as the bin next to
    /// it.
    fn drawn_edges(&self) -> Vec<f64> {
        let mut edges = self.inner_edges().to_vec();
        if let [first, second, ..] = edges[..] {
            if self.ends[0] {
                edges.insert(0, 2.0 * first - second);
            }
        }
        if let [.., before, last] = edges[..] {
            if self.ends[1] {
                edges.push(2.0 * last - before);
            }
        }
        edges
    }

    /// The plot's axis across `from` to `to` on screen, over the drawn edges
    /// `edges`; `None` for a histogram of no values.
    fn axis(edges: &[f64], from: f32, to: f32) -> Option<Scale> {
        Some(Scale {
            lo: *edges.first()?,
            hi: *edges.last()?,
            screen_lo: from + 1.0,
            screen_hi: to - 1.0,
        })
    }

    /// Where `value` stands in the histogram drawn across `from` to `to` on
    /// screen: at its place on the axis, and in the middle of the end bin for
    /// one that an end bin holds. `None` for a histogram of no values.
    pub(crate) fn place_of(&self, value: f64, from: f32, to: f32) -> Option<f32> {
        let edges = self.drawn_edges();
        let x = Self::axis(&edges, from, to)?;
        let inner = self.inner_edges();
        let middle = |k: usize| (edges[k] + edges[k + 1]) / 2.0;
        let shown = if self.ends[0] && value < *inner.first()? {
            middle(0)
        } else if self.ends[1] && value >= *inner.last()? {
            middle(edges.len() - 2)
        } else {
            value
        };
        Some(x.at(shown))
    }

    /// How many items each bin holds.
    #[cfg(any(test, feature = "mcp"))]
    pub(crate) fn counts(&self) -> Vec<usize> {
        self.bins.iter().map(Vec::len).collect()
    }

    /// The item a click on bin `k` selects: the one after `selected` in the
    /// bin's order when `selected` is in it, wrapping round, and the bin's
    /// first otherwise, so repeated clicks step through the bin's items.
    pub(crate) fn next_in_bin(&self, k: usize, selected: Option<usize>) -> Option<usize> {
        let bin = self.bins.get(k)?;
        let first = bin.first()?.0;
        let Some(at) = selected.and_then(|s| bin.iter().position(|(i, _)| *i == s)) else {
            return Some(first);
        };
        Some(bin[(at + 1) % bin.len()].0)
    }

    /// The least and the greatest value that, both included, bound exactly the
    /// items of bin `k`, `None` for the open side of an end bin; `None` for a
    /// bin that holds nothing.
    ///
    /// Each is the bin's edge as the tooltip prints it where that keeps the
    /// same items, and otherwise the bin's own smallest or largest value: a
    /// bin does not include its upper edge, so an edge that is the next bin's
    /// smallest value would take that item in as well.
    pub(crate) fn inclusive_bounds(&self, k: usize) -> Option<[Option<f64>; 2]> {
        let bin = self.bins.get(k)?;
        let (lowest, highest) = (bin.first()?.1, bin.last()?.1);
        let below = self.bins[..k].iter().rev().find_map(|bin| bin.last());
        let above = self.bins[k + 1..].iter().find_map(|bin| bin.first());
        let decimals = edge_decimals(self.inner_edges());
        let printed = |edge: f64| format!("{edge:.decimals$}").parse::<f64>().ok();
        let min = printed(self.edges[k])
            .filter(|&edge| edge <= lowest && below.is_none_or(|(_, v)| *v < edge))
            .unwrap_or(lowest);
        let max = printed(self.edges[k + 1])
            .filter(|&edge| edge >= highest && above.is_none_or(|(_, v)| *v > edge))
            .unwrap_or(highest);
        let [first, last] = [k == 0, k + 1 == self.bins.len()];
        Some([
            (!(first && self.ends[0])).then_some(min),
            (!(last && self.ends[1])).then_some(max),
        ])
    }

    /// The bin holding item `item`, if any.
    pub(crate) fn bin_holding(&self, item: usize) -> Option<usize> {
        self.bins
            .iter()
            .position(|bin| bin.iter().any(|(i, _)| *i == item))
    }
}

/// The bin edges for `values` (sorted or not, all finite) whose two
/// standard-deviation bounds are `two_sd`, by the rule in the module's
/// documentation; empty for no values.
pub(crate) fn bin_edges(values: &[f64], two_sd: [f64; 2]) -> Vec<f64> {
    let Some(lo) = values.iter().copied().reduce(f64::min) else {
        return Vec::new();
    };
    let hi = values.iter().copied().fold(lo, f64::max);
    let span = hi - lo;
    if span <= 1e-9 * lo.abs().max(hi.abs()) {
        let width = ladder_step(lo.abs() / 5.0).unwrap_or(1.0);
        return vec![lo - width / 2.0, lo + width / 2.0];
    }
    let target = (values.len() as f64)
        .sqrt()
        .ceil()
        .clamp(MIN_BINS as f64, MAX_BINS as f64);
    let step = nearest_step(span / target);
    // The bounds of the values' own statistics lie within a spread of them;
    // held there, bounds handed in from elsewhere cannot make a histogram of
    // a thousand empty bins.
    let marks = two_sd
        .into_iter()
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(lo - span, hi + span));
    let lo = marks.clone().fold(lo, f64::min);
    let hi = marks.fold(hi, f64::max);
    let first = (lo / step + 1e-9).floor() as i64;
    let last = (hi / step + 1e-9).floor() as i64 + 1;
    (first..=last).map(|k| k as f64 * step).collect()
}

/// The bin edges for more than [`WHOLE_RANGE_MAX_COUNT`] values, `sorted` in
/// increasing order, and which of the two outer bins are end bins; `None` for
/// fewer values, and where the two percentiles agree, which leaves no range to
/// divide.
///
/// Every edge is a multiple of the step, an end bin's outer one included, so
/// an end bin holds the values from its lower edge up to, and not including,
/// its upper edge as every other bin does.
fn end_bin_edges(sorted: &[f64]) -> Option<(Vec<f64>, [bool; 2])> {
    if sorted.len() <= WHOLE_RANGE_MAX_COUNT {
        return None;
    }
    let [lo, hi] = BINNED_QUANTILES.map(|q| quantile_of_sorted(sorted, q));
    let span = hi - lo;
    if span <= 1e-9 * lo.abs().max(hi.abs()) {
        return None;
    }
    let step = nearest_step(span / MAX_BINS as f64);
    // The multiple of the step at or below a value.
    let below = |value: f64| (value / step + 1e-9).floor();
    let (first, last) = (below(lo), below(hi) + 1.0);
    let count = (last - first) as usize;
    let mut edges: Vec<f64> = (0..=count).map(|k| (first + k as f64) * step).collect();
    let smallest = below(*sorted.first()?);
    let largest = below(*sorted.last()?);
    let ends = [smallest < first, largest >= last];
    if ends[0] {
        edges.insert(0, smallest * step);
    }
    if ends[1] {
        edges.push((largest + 1.0) * step);
    }
    Some((edges, ends))
}

/// The step of the 1/2/5 ladder nearest `rough` on a log scale, for a
/// positive finite `rough`.
pub(crate) fn nearest_step(rough: f64) -> f64 {
    let decade = 10.0_f64.powf(rough.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|m| m * decade)
        .min_by(|a, b| (a / rough).ln().abs().total_cmp(&(b / rough).ln().abs()))
        .unwrap_or(decade)
}

/// The bin of `edges` that holds `value`, one of the values the edges were
/// made for: from its lower edge up to, and not including, its upper one.
/// `step` is the width of the narrowest bin, a billionth of which is allowed
/// for rounding.
///
/// The edges cover every such value, so a value that rounding puts a hair
/// past the first or last edge, as it can where the values' spread is a
/// hundred-millionth of their size, is held in the outer bin rather than
/// dropped.
fn bin_of(edges: &[f64], step: f64, value: f64) -> Option<usize> {
    let bins = edges.len().checked_sub(1).filter(|&n| n > 0)?;
    Some(edges[1..bins].partition_point(|&edge| edge <= value + 1e-9 * step))
}

/// Decimals that tell two edges `step` apart, and no more.
pub(crate) fn decimals_for(step: f64) -> usize {
    if step.is_finite() && step > 0.0 {
        (-step.log10() - 1e-9).ceil().clamp(0.0, 9.0) as usize
    } else {
        3
    }
}

/// The fewest decimals that print every one of `edges` exactly, at most one
/// more than [`decimals_for`] the bin width gives, and that cap where none
/// does.
///
/// For edges at multiples of a step of the 1/2/5 ladder, as the parameter
/// table's are, that is [`decimals_for`] the step; the measurement scale
/// dialog's edges are at odd multiples of half a step, which need one more
/// digit where the step starts with 1 or 5 (`±0.5` for a step of `1`). A
/// one-bin histogram of the parameter table, for a camera with one image, has
/// its edges half a width either side of an arbitrary value, which no count of
/// decimals prints exactly: the cap prints them with the one extra digit a
/// half-width edge can need, rather than with the value's rounding noise. Each
/// edge is compared to its print to a millionth of a part, so a multiple of
/// `0.1` that floating point holds as `0.30000000000000004` still prints with
/// one decimal.
pub(crate) fn edge_decimals(edges: &[f64]) -> usize {
    let cap = match edges {
        [a, b, ..] => (decimals_for(b - a) + 1).min(9),
        _ => 9,
    };
    (0..=cap)
        .find(|&decimals| {
            edges.iter().all(|&edge| {
                let printed = format!("{edge:.decimals$}")
                    .parse::<f64>()
                    .unwrap_or(f64::NAN);
                !edge.is_finite() || (printed - edge).abs() <= 1e-6 * 10f64.powi(-(decimals as i32))
            })
        })
        .unwrap_or(cap)
}

/// An edge or tick: `0` for a value that rounds to zero, and a negative one
/// with the minus the panel's other numbers print (U+2212).
pub(crate) fn edge_text(value: f64, decimals: usize) -> String {
    let text = format!("{:.decimals$}", value.abs());
    if text.chars().all(|c| c == '0' || c == '.') {
        "0".to_string()
    } else if value < 0.0 {
        format!("\u{2212}{text}")
    } else {
        text
    }
}

/// What one histogram is about, for its tooltips and its bins' names.
pub(crate) struct Labels<'a> {
    /// The quantity, `focal`, `Δcx`, `ωz` as a parameter row's label names
    /// it, the Colour Model panel's `exposure offset`, or the measurement
    /// scale dialog's `deviation from the median`.
    pub(crate) component: &'a str,
    /// The unit its values are in, `%`, `px`, `mrad per short side`, `stops`,
    /// or empty for the radial coefficients.
    pub(crate) unit: &'a str,
    /// What one value belongs to, singular then plural: `image` and `images`
    /// or `point` and `points` in the panels, `measurement` and `measurements`
    /// in the measurement scale dialog.
    pub(crate) items: [&'a str; 2],
    /// What a bin's name opens with before the quantity, `per image` in the
    /// parameter table, or empty for nothing.
    pub(crate) per: &'a str,
    /// Whether a click on a bin selects the next of its items, and its tooltip
    /// says so. The measurement scale dialog's bins select nothing.
    pub(crate) selects: bool,
    /// A value as the tooltip lists it, in the row's spelling.
    pub(crate) value: &'a dyn Fn(f64) -> String,
    /// An item's name: an image's, a point's or a measurement's.
    pub(crate) name: &'a dyn Fn(usize) -> String,
}

/// The items a histogram marks the bins of, by index.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Highlight {
    /// The selected item, whose bin is outlined over the height of the plot.
    pub(crate) selected: Option<usize>,
    /// The item hovered in any panel, whose bin has a brighter bar and a
    /// translucent band behind it over the height of the plot.
    pub(crate) hovered: Option<usize>,
}

/// What the pointer did on a histogram this frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HistogramResponse {
    /// The item a click on a bin selected, with which of G1's clicks it was;
    /// always `None` where [`Labels::selects`] is false.
    pub(crate) select: Option<(usize, Click)>,
    /// The item the next click on the bin under the pointer selects; always
    /// `None` where [`Labels::selects`] is false.
    pub(crate) hovered: Option<usize>,
}

/// Paint `histogram` `width` wide and handle the pointer over its bins.
///
/// The bars are the bins' counts, scaled to the fullest bin. The mean is a
/// solid line and the two-standard-deviation bounds dashed ones, in the
/// colour of the projection plot's ideal map, and zero a grey line, each where
/// it is on the axis, which an end bin is not. The bin holding the
/// selected item is outlined, and the one holding the hovered item has a
/// brighter bar with a translucent band behind it. The outline and the band
/// span the height of the plot rather than the bar's: a bin of one item in 50
/// can have a bar a pixel tall, and a mark that size is not seen. Hovering a
/// bin gives it both marks and lists its items in a tooltip, and where
/// [`Labels::selects`] holds a click selects the next of them
/// ([`Histogram::next_in_bin`]).
pub(crate) fn show_histogram(
    ui: &mut egui::Ui,
    id: egui::Id,
    histogram: &Histogram,
    labels: &Labels<'_>,
    highlight: Highlight,
    width: f32,
) -> HistogramResponse {
    let Highlight { selected, hovered } = highlight;
    let mut out = HistogramResponse::default();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, HEIGHT), Sense::hover());
    let edges = histogram.drawn_edges();
    let inner = histogram.inner_edges();
    let bars = Rect::from_min_size(rect.min, Vec2::new(rect.width(), BARS_HEIGHT));
    let Some(x) = Histogram::axis(&edges, bars.left(), bars.right()) else {
        return out;
    };
    let on_axis = |value: f64| match inner {
        [first, .., last] => (*first..=*last).contains(&value),
        _ => false,
    };
    let palette = Palette::resolve(ui.visuals());
    let decimals = edge_decimals(inner);
    let fullest = histogram
        .bins
        .iter()
        .map(Vec::len)
        .max()
        .unwrap_or(0)
        .max(1);
    let total: usize = histogram.bins.iter().map(Vec::len).sum();
    let selected_bin = selected.and_then(|s| histogram.bin_holding(s));
    let hovered_bin = hovered.and_then(|h| histogram.bin_holding(h));
    let unit = if labels.unit.is_empty() {
        String::new()
    } else {
        format!(" {}", labels.unit)
    };

    let painter = ui.painter_at(rect.expand(1.0));
    let mut shapes = Vec::new();
    for (k, bin) in histogram.bins.iter().enumerate() {
        if bin.is_empty() {
            continue;
        }
        let column = Rect::from_x_y_ranges(x.at(edges[k])..=x.at(edges[k + 1]), bars.y_range());
        let from = edge_text(histogram.edges[k], decimals);
        let to = edge_text(histogram.edges[k + 1], decimals);
        let end = (histogram.ends[0] && k == 0) || (histogram.ends[1] && k + 1 == edges.len() - 1);
        // The range as the bin's name states it and as its tooltip does.
        let [named, stated] = if !end {
            [
                format!("{from} to {to}{unit}"),
                format!("from {from} to {to}{unit}"),
            ]
        } else if k == 0 {
            [(); 2].map(|()| format!("below {to}{unit}"))
        } else {
            [(); 2].map(|()| format!("{from}{unit} or more"))
        };
        let count = bin.len();
        let [one, many] = labels.items;
        let items = if count == 1 { one } else { many };
        // A bin that selects nothing senses the hover alone, and is listed as
        // a label rather than a button, so nothing offers a click that does
        // nothing.
        let (sense, role) = if labels.selects {
            (Sense::click(), egui::Role::Button)
        } else {
            (Sense::hover(), egui::Role::Label)
        };
        let response = ui.interact(column, id.with(k), sense);
        let per = if labels.per.is_empty() {
            String::new()
        } else {
            format!("{} ", labels.per)
        };
        let name = format!("{per}{} {named}: {count} {items}", labels.component);
        response.widget_info(|| egui::WidgetInfo::labeled(role, true, &name));
        let next = if labels.selects {
            // Only the selected item's bin is searched for it.
            histogram.next_in_bin(k, selected.filter(|_| selected_bin == Some(k)))
        } else {
            None
        };
        let under_pointer = response.hovered();
        if under_pointer {
            out.hovered = next;
        }
        if response.clicked() {
            out.select = next.map(|next| (next, Click::now(ui)));
        }
        response.on_hover_ui(|ui| {
            ui.label(format!(
                "{} {stated}: {count} of {total} {many}",
                labels.component
            ));
            if end {
                ui.label(
                    egui::RichText::new("This bin holds every value past this end of the axis.")
                        .weak(),
                );
            }
            for &(item, value) in bin.iter().take(LISTED) {
                ui.monospace(format!(
                    "{}  {}",
                    (labels.name)(item),
                    (labels.value)(value)
                ));
            }
            if count > LISTED {
                ui.label(format!("… and {} more", count - LISTED));
            }
            if let Some(next) = next {
                let line = if Some(next) == selected {
                    format!("{} is selected.", (labels.name)(next))
                } else {
                    format!("Click to select {}.", (labels.name)(next))
                };
                ui.label(egui::RichText::new(line).weak());
            }
        });

        let height = (BARS_HEIGHT - 2.0) * count as f32 / fullest as f32;
        let bar = Rect::from_x_y_ranges(
            (column.left() + 0.5)..=(column.right() - 0.5),
            (bars.bottom() - height)..=bars.bottom(),
        );
        // The bar's own column over the height of the plot, which the marks
        // take, so they are seen whatever the count is and the bar's height
        // stays the count's.
        let mark = Rect::from_x_y_ranges(bar.x_range(), bars.y_range());
        let fill = if under_pointer || hovered_bin == Some(k) {
            shapes.push(Shape::rect_filled(
                mark,
                0.0,
                palette.model.gamma_multiply(0.3),
            ));
            palette.model
        } else {
            palette.model.gamma_multiply(0.6)
        };
        shapes.push(Shape::rect_filled(bar, 0.0, fill));
        if under_pointer || selected_bin == Some(k) {
            shapes.push(Shape::rect_stroke(
                mark,
                0.0,
                Stroke::new(1.0, ui.visuals().strong_text_color()),
                egui::StrokeKind::Outside,
            ));
        }
    }

    // Zero first, so the mean drawn over it stays visible where the two meet,
    // as they do right after a solve.
    let rule = |value: f64| {
        let px = x.at(value);
        [Pos2::new(px, bars.top()), Pos2::new(px, bars.bottom())]
    };
    if on_axis(0.0) {
        painter.line_segment(rule(0.0), Stroke::new(1.0, palette.axis));
    }
    painter.extend(shapes);
    painter.line_segment(
        [bars.left_bottom(), bars.right_bottom()],
        Stroke::new(1.0, palette.axis),
    );
    for bound in histogram.two_sd {
        if bound != histogram.mean && on_axis(bound) {
            painter.extend(Shape::dashed_line(
                &rule(bound),
                Stroke::new(1.0, palette.ideal),
                DASH.0 / 2.0,
                DASH.1 / 2.0,
            ));
        }
    }
    if on_axis(histogram.mean) {
        painter.line_segment(rule(histogram.mean), Stroke::new(1.5, palette.ideal));
    }

    // Tick labels on the ladder, each centred under its tick, moved inward
    // where that would run past the histogram's ends, and left off where it
    // would run into the one before it. An end bin has a `<` or a `>` under it
    // instead, which the ticks keep clear of.
    let font = FontId::proportional(SMALL_FONT);
    let count = ((width / 45.0) as usize).max(2);
    let mut right_of_last = f32::NEG_INFINITY;
    let mut right_limit = rect.right();
    for (end, mark, at) in [
        (histogram.ends[0], "<", edges[..2].iter().sum::<f64>() / 2.0),
        (
            histogram.ends[1],
            ">",
            edges[edges.len() - 2..].iter().sum::<f64>() / 2.0,
        ),
    ] {
        if !end {
            continue;
        }
        let label = painter.layout_no_wrap(mark.to_string(), font.clone(), palette.text);
        let left = x.at(at) - label.size().x / 2.0;
        if mark == "<" {
            right_of_last = left + label.size().x;
        } else {
            right_limit = left - 4.0;
        }
        painter.galley(Pos2::new(left, bars.bottom() + 1.0), label, palette.text);
    }
    let marks = match inner {
        [first, .., last] => ticks(*first, *last, count),
        _ => Vec::new(),
    };
    let tick_decimals = match marks.as_slice() {
        [a, b, ..] => decimals_for(b - a),
        _ => decimals,
    };
    for value in marks {
        let px = x.at(value);
        let label =
            painter.layout_no_wrap(edge_text(value, tick_decimals), font.clone(), palette.text);
        let left = (px - label.size().x / 2.0)
            .min(right_limit - label.size().x)
            .max(rect.left());
        let at = Pos2::new(left, bars.bottom() + 1.0);
        if at.x < right_of_last + 4.0 || at.x + label.size().x > right_limit + 0.5 {
            continue;
        }
        painter.line_segment(
            [
                Pos2::new(px, bars.bottom()),
                Pos2::new(px, bars.bottom() + 2.0),
            ],
            Stroke::new(1.0, palette.axis),
        );
        right_of_last = at.x + label.size().x;
        painter.galley(at, label, palette.text);
    }
    out
}
