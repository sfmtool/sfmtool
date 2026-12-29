// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The view-direction term of the track Track View draws: the line under the
//! header that states its size, the picture the line opens, and what *View
//! Direction* multiplies a row's tile by.
//!
//! `specs/gui/track-view.md` § "The picture of the view-direction term" and
//! § "View Direction" are the design. A [`TermView`] holds everything read
//! from the track and its reconstruction: the coefficients a commit of the
//! track would write, and each observation's direction with what the term says
//! of it, by core's functions. The rest of the first half of this file is the
//! picture's geometry, pure, so that a test reads it without a window; the
//! second half draws.

use std::sync::Arc;

use eframe::egui;
use sfmtool_core::bench::{committed_view_direction_term, EditableTrack, Observation, Verdict};
use sfmtool_core::reconstruction::inconsistent_colour::{ColourResidual, NoColourResidualReason};
use sfmtool_core::reconstruction::{
    view_direction_in_patch_frame, view_direction_term_mean_stops, view_direction_term_range_stops,
    view_direction_term_size_stops, view_direction_term_stops, ViewDirectionTermValue,
};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};

use super::colour_residual::{chroma, level, no_residual_text};
use crate::bench::live::Evaluation;
use crate::colormap::{ramp, DIVERGING_COLORMAP};

/// Side of the picture, in points.
const PICTURE_SIDE: f32 = 160.0;
/// The disc's radius in the picture, in points: the rest of the square is room
/// for the marks on the rim.
const DISC_RADIUS: f32 = 72.0;
/// Texels a side of the disc's texture: two a point.
const DISC_TEXELS: usize = 2 * (2 * DISC_RADIUS as usize);
/// How opaque the shade is outside the hull of the marks, over the panel's
/// background.
const OUTSIDE_HULL_STRENGTH: f32 = 0.35;
/// The colour of a mark no residual fills: the fill of a calibrated image's
/// view that has none, and the line of an empty mark. No shade of the ramp is
/// near it.
pub(super) const MARK_FILL: egui::Color32 = egui::Color32::from_rgb(245, 200, 60);
/// The dark edge that sets a mark off from the shade under it.
const MARK_EDGE: egui::Color32 = egui::Color32::from_gray(20);
/// How opaque the mark of a row that is not `in` is.
pub(super) const NOT_IN_STRENGTH: f32 = 0.45;
/// A mark's radius, and that of the mark of the hovered image.
pub(super) const MARK_RADIUS: f32 = 4.0;
pub(super) const HOVERED_MARK_RADIUS: f32 = 6.5;
/// Side of the square a mark answers the pointer in.
const MARK_HIT_SIDE: f32 = 13.0;

/// The accessible name of the picture.
pub(super) const PICTURE_NAME: &str = "View direction picture";

/// What the picture's own hover says, away from a mark: this, what the colour
/// is ([`TermView::colour_hover`]) and [`MARKS_HOVER`].
const DIRECTIONS_HOVER: &str = "The directions in front of the patch, seen along its normal: the \
    normal is at the centre, the rings are at 30\u{b0} and 60\u{b0} from it and the rim at \
    90\u{b0}, with the patch's u to the right and its v up.";
const MARKS_HOVER: &str =
    "Each mark is one view; click it to select its image. It is filled with the brightness its \
    photograph shows, on the same scale, so one the colour of the disc around it agrees with the \
    prediction; a yellow one has no colour residual to fill it by, or one still being \
    evaluated. An empty circle is \
    a view of an image that is not calibrated, and a triangle on the rim a view from behind the \
    patch";

/// One observation of the track, as the term reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TermRow {
    /// The unit direction from the patch to the camera, along the patch's
    /// `u`, `v` and normal: `None` where the image gives none.
    direction: Option<[f64; 3]>,
    /// Whether the row's image is calibrated in the colour model.
    calibrated: bool,
    /// Whether the row is `in`, so a commit keeps it.
    kept: bool,
    /// The colour residual of the row's view, or why it has none; `None` where
    /// the track has no evaluation of its current inputs to read it.
    residual: Option<Result<ColourResidual, NoColourResidualReason>>,
}

/// What Track View shows of a track's view-direction term. Made by
/// [`TermView::of`] and kept while the track, the version and the state of the
/// track's evaluation stand.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct TermView {
    /// The coefficients a commit of the track would write, or `None` for a
    /// track with no term.
    pub(super) term: Option<[f32; 3]>,
    /// The line under the header.
    pub(super) line: String,
    /// Whether the line opens the picture: the track has a patch that is not
    /// at infinity.
    pub(super) opens: bool,
    /// One entry per observation of the track.
    rows: Vec<TermRow>,
    /// Whether an evaluation of the track's current inputs is on its way, so
    /// that the residuals it will read are not known yet.
    evaluating: bool,
    /// The mean of the term over the `in` views of calibrated images, or
    /// `None` with no term or no such view.
    mean: Option<f64>,
}

impl TermView {
    /// The view of `track`, a track of `edited`, or `None` at the cluster
    /// stage, which has no patch. `evaluation` is where the track's evaluation
    /// stands. The view takes the residuals the track carries only where they
    /// are of its current inputs: a mark adds its residual to what the term
    /// predicts of the track as it stands, and a residual read before an edit
    /// is of another prediction.
    pub(super) fn of(
        edited: &EditedReconstruction,
        track: &EditableTrack,
        evaluation: &Evaluation,
    ) -> Option<Self> {
        let current = *evaluation == Evaluation::Current;
        let payload = track.track()?;
        let patch = (payload.patch_frame.as_ref()).filter(|_| !payload.at_infinity);
        let image_set = &edited.base.image_set;
        let records = image_set.colour_model().model().images();
        let row = |observation: &Observation| {
            let image = observation.image as usize;
            let direction = patch.and_then(|patch| {
                let camera = crate::scene::image_intrinsics(image_set, image)?;
                let site = observation.site();
                view_direction_in_patch_frame(image_set, &camera, patch, image, site)
            });
            TermRow {
                direction,
                calibrated: records.get(image).is_some_and(|record| record.calibrated),
                kept: observation.verdict == Verdict::In,
                residual: (observation.track.as_ref())
                    .filter(|_| current)
                    .and_then(|m| m.colour_residual),
            }
        };
        let mut view = Self {
            term: patch.and_then(|_| committed_view_direction_term(edited, track)),
            line: String::new(),
            opens: patch.is_some(),
            rows: track.observations.iter().map(row).collect(),
            evaluating: *evaluation == Evaluation::Evaluating,
            mean: None,
        };
        let kept: Vec<_> = (0..view.rows.len()).map(|o| view.kept_value(o)).collect();
        view.mean = view_direction_term_mean_stops(&kept);
        view.line = match view.term {
            Some(term) => {
                let size = view_direction_term_size_stops(term);
                match view_direction_term_range_stops(&kept) {
                    Some(range) => {
                        format!("View direction: {size:.2} stops, {range:.2} over the views")
                    }
                    None => format!("View direction: {size:.2} stops"),
                }
            }
            None => match view.why_no_term(edited, track) {
                Some(why) => format!("View direction: no term, {why}"),
                None => "View direction: no term".to_string(),
            },
        };
        Some(view)
    }

    /// Why the track has no term, where what the version stores says so.
    fn why_no_term(&self, edited: &EditedReconstruction, track: &EditableTrack) -> Option<String> {
        if track.track()?.at_infinity {
            return Some("a point at infinity".to_string());
        }
        if !self.opens {
            return Some("no patch normal".to_string());
        }
        let model = edited.base.image_set.colour_model();
        if !(model.model().images().iter()).any(|record| record.calibrated) {
            return Some("no calibrated image".to_string());
        }
        let Some(origin) = track.origin.and_then(|origin| edited.point(origin.point)) else {
            return Some("a track that is not a point yet".to_string());
        };
        if origin.view_direction_term().is_some() {
            return Some("a commit of the edited track drops it".to_string());
        }
        if origin.is_held_or_ranged() {
            return Some("a constraint holds the point".to_string());
        }
        // The track has a patch and is finite, but the point it was read from
        // may not be: a fit can bring a point in from infinity.
        if origin.point().is_at_infinity() {
            return Some("the stored point is at infinity".to_string());
        }
        if !origin.can_have_view_direction_term() {
            return Some("the stored point has no patch normal".to_string());
        }
        let asked = model.calibration()?.view_direction_term?.min_views as usize;
        let seen = (self.rows.iter())
            .filter(|row| row.kept && row.calibrated)
            .count();
        (seen < asked)
            .then(|| format!("{seen} views of calibrated images, where a calibration asks {asked}"))
    }

    /// What the term says of observation `observation`: `None` with no term
    /// and where its image gives no direction.
    fn value(&self, observation: usize) -> Option<ViewDirectionTermValue> {
        let row = self.rows.get(observation)?;
        Some(ViewDirectionTermValue {
            stops: view_direction_term_stops(self.term?, row.direction?),
            image_calibrated: row.calibrated,
        })
    }

    /// [`Self::value`] of a row that is `in`, which the mean and the range
    /// are taken over.
    fn kept_value(&self, observation: usize) -> Option<ViewDirectionTermValue> {
        self.value(observation)
            .filter(|_| self.rows[observation].kept)
    }

    /// What *View Direction* multiplies the light of `observation`'s tile by:
    /// `2^(b · (d_ref − d_j))`, which brings it from the brightness the term
    /// predicts from its own direction to the one it predicts from
    /// `reference`'s. `None` where the term says nothing of either.
    pub(super) fn tile_gain(&self, observation: usize, reference: usize) -> Option<f32> {
        let stops = self.value(reference)?.stops - self.value(observation)?.stops;
        Some(stops.exp2() as f32)
    }

    /// The marks of the picture, in the order of the observations: one for
    /// each whose image gives a direction.
    fn marks(&self) -> Vec<Mark> {
        (self.rows.iter().enumerate())
            .filter_map(|(observation, row)| {
                let direction = row.direction?;
                Some(Mark {
                    observation,
                    at: disc_position(direction),
                    behind: direction[2] < 0.0,
                    calibrated: row.calibrated,
                    kept: row.kept,
                    shown: self.shown(observation),
                })
            })
            .collect()
    }

    /// The convex hull of the marks the term was fitted from: those of the
    /// `in` views of calibrated images.
    fn hull(&self) -> Vec<[f64; 2]> {
        let marks = self.marks();
        let used = marks.iter().filter(|mark| mark.kept && mark.calibrated);
        convex_hull(used.map(|mark| mark.at).collect())
    }

    /// The viewing angle of `observation`, in degrees from the patch's normal.
    fn viewing_angle_deg(&self, observation: usize) -> Option<f64> {
        let [_, _, along_normal] = self.rows.get(observation)?.direction?;
        Some(along_normal.clamp(-1.0, 1.0).acos().to_degrees())
    }

    /// The value of the term that the picture's zero stands for: its mean over
    /// the views, or `0` where there is no view to take a mean of.
    fn zero(&self) -> f64 {
        self.mean.unwrap_or(0.0)
    }

    /// What the term predicts of `observation` against [`Self::zero`], in
    /// stops.
    fn prediction(&self, observation: usize) -> Option<f64> {
        Some(self.value(observation)?.stops - self.zero())
    }

    /// The colour residual of `observation`'s view.
    fn residual(&self, observation: usize) -> Option<&ColourResidual> {
        self.rows.get(observation)?.residual.as_ref()?.as_ref().ok()
    }

    /// Whether the residual of `observation`'s view is still to be read: an
    /// evaluation is on its way, and the image is one it can be read in.
    fn awaits_residual(&self, observation: usize) -> bool {
        self.evaluating && self.rows.get(observation).is_some_and(|row| row.calibrated)
    }

    /// What the photograph of `observation` shows against [`Self::zero`], in
    /// stops: what the term predicts of it plus the level of its colour
    /// residual. `None` where it has no residual, and with no term, whose disc
    /// has no shade to compare it with.
    fn shown(&self, observation: usize) -> Option<f64> {
        let residual = self.residual(observation)?;
        Some(self.prediction(observation)? + f64::from(residual.level_stops))
    }

    /// The lines a mark's hover view adds under its image's name.
    fn mark_lines(&self, observation: usize) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(angle) = self.viewing_angle_deg(observation) {
            let behind = if angle > 90.0 {
                ", behind the patch"
            } else {
                ""
            };
            lines.push(format!("Viewing angle: {angle:.1}\u{b0}{behind}"));
        }
        if let Some(stops) = self.prediction(observation) {
            let against = match self.mean {
                Some(_) => "against the mean of the views",
                None => {
                    "from the term's zero, with no calibrated view in the track to take a mean of"
                }
            };
            lines.push(format!(
                "Predicted: {} stops {against}",
                signed_stops(stops)
            ));
        }
        let Some(row) = self.rows.get(observation) else {
            return lines;
        };
        if self.awaits_residual(observation) {
            lines.push("Residual: being evaluated".to_string());
        }
        match row.residual {
            Some(Ok(residual)) => lines.push(format!(
                "Residual: {} stops level, {} chroma",
                level(&residual),
                chroma(&residual)
            )),
            // Said below, of the image.
            Some(Err(NoColourResidualReason::ImageNotCalibrated)) | None => {}
            Some(Err(reason)) => {
                lines.push(format!("No colour residual: {}", no_residual_text(reason)));
            }
        }
        // Said of a mean and a range only where the picture has them.
        let has_mean = self.mean.is_some();
        if !row.calibrated {
            let left_out = if has_mean {
                ", so it is not in the mean or the range"
            } else {
                ""
            };
            lines.push(format!(
                "Not calibrated: its colours are not known to the model{left_out}"
            ));
        }
        if !row.kept {
            let left_out = if has_mean {
                ": it is not in the mean or the range"
            } else {
                ""
            };
            lines.push(format!("Not in the track{left_out}"));
        }
        lines
    }

    /// What the picture's hover says of the disc's colour.
    fn colour_hover(&self) -> &'static str {
        match (self.term, self.mean) {
            (None, _) => "It has no colour, since the track has no view-direction term.",
            (Some(_), Some(_)) => {
                "The colour is the brightness the view-direction term predicts from a direction, \
                 in stops, less its mean over the views, and is fainter where no photograph \
                 around it says anything."
            }
            (Some(_), None) => {
                "The colour is the brightness the view-direction term predicts from a direction, \
                 in stops, and is faint, since the track has no view of a calibrated image."
            }
        }
    }

    /// The accessible name of `observation`'s mark, for the image `image`
    /// named `name`: it states what the mark's hover does.
    pub(super) fn mark_name(&self, observation: usize, image: usize, name: &str) -> String {
        let angle = self.viewing_angle_deg(observation).unwrap_or(f64::NAN);
        let mut text = format!("View direction of image {image} {name}: {angle:.1}\u{b0}");
        if let Some(stops) = self.prediction(observation) {
            text += &format!(", {} stops", signed_stops(stops));
        }
        if let Some(residual) = self.residual(observation) {
            text += &format!(", residual {}", level(residual));
        } else if self.awaits_residual(observation) {
            text += ", residual being evaluated";
        }
        if self
            .rows
            .get(observation)
            .is_some_and(|row| !row.calibrated)
        {
            text += ", not calibrated";
        }
        text
    }
}

/// One mark of the picture, in the unit disc.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Mark {
    observation: usize,
    /// Its place, `u` to the right and `v` up, the rim at distance `1`.
    at: [f64; 2],
    /// Whether the view is from behind the patch, which puts it on the rim.
    behind: bool,
    calibrated: bool,
    kept: bool,
    /// What the view's photograph shows, in stops against the picture's zero
    /// ([`TermView::shown`]).
    shown: Option<f64>,
}

impl Mark {
    /// The colour the mark is filled with, on the disc's scale, which ends at
    /// `end` stops: what its photograph shows, or [`MARK_FILL`] where it has
    /// nothing to be filled by, a view with no residual or a disc with no
    /// shade. `None` for an image that is not calibrated, whose mark is empty.
    fn fill(&self, end: Option<f64>) -> Option<egui::Color32> {
        self.calibrated.then(|| {
            let end = end.filter(|&end| end > 0.0);
            (self.shown.zip(end)).map_or(MARK_FILL, |(shown, end)| shade_colour(shown, end))
        })
    }
}

/// Where the direction `[d_u, d_v, d_n]` is on the unit disc: at the distance
/// of its angle from the normal over 90°, toward its `u` and `v`. A direction
/// from behind the patch is on the rim, and one straight behind it, which
/// points no way across the patch, at `+u`.
fn disc_position([u, v, n]: [f64; 3]) -> [f64; 2] {
    let across = u.hypot(v);
    if across == 0.0 {
        return [if n < 0.0 { 1.0 } else { 0.0 }, 0.0];
    }
    let distance = (across.atan2(n) / std::f64::consts::FRAC_PI_2).min(1.0);
    [u / across * distance, v / across * distance]
}

/// The direction at the place `[x, y]` of the unit disc: the inverse of
/// [`disc_position`] over the directions in front of the patch. `None`
/// outside the disc.
fn direction_at([x, y]: [f64; 2]) -> Option<[f64; 3]> {
    let distance = x.hypot(y);
    if distance > 1.0 {
        return None;
    }
    if distance == 0.0 {
        return Some([0.0, 0.0, 1.0]);
    }
    let (sin, cos) = (distance * std::f64::consts::FRAC_PI_2).sin_cos();
    Some([sin * x / distance, sin * y / distance, cos])
}

/// The largest magnitude the term `coefficients` less `mean` takes over the
/// directions of the disc, in stops: what the ends of the picture's scale
/// stand for.
///
/// Over the hemisphere the term is largest at its own direction where that is
/// in front of the patch and otherwise on the rim, and smallest opposite.
pub(super) fn largest_shade(coefficients: [f32; 3], mean: f64) -> f64 {
    let [u, v, n] = coefficients.map(f64::from);
    let (across, size) = (u.hypot(v), u.hypot(v).hypot(n));
    let highest = if n >= 0.0 { size } else { across };
    let lowest = if n <= 0.0 { -size } else { -across };
    (highest - mean).max(mean - lowest)
}

/// The convex hull of `points`, counter-clockwise from the leftmost, without
/// the points along its edges: fewer than three where they are on one line.
fn convex_hull(mut points: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    points.dedup();
    if points.len() < 3 {
        return points;
    }
    let half = |points: &mut dyn Iterator<Item = [f64; 2]>| {
        let mut chain: Vec<[f64; 2]> = Vec::new();
        for point in points {
            while let [.., a, b] = chain[..] {
                if turn(a, b, point) > 0.0 {
                    break;
                }
                chain.pop();
            }
            chain.push(point);
        }
        // The other half begins with this one's last point.
        chain.pop();
        chain
    };
    let mut hull = half(&mut points.iter().copied());
    hull.extend(half(&mut points.iter().rev().copied()));
    hull
}

/// Twice the signed area of the triangle `a`, `b`, `c`: positive where they
/// turn counter-clockwise, with `y` up.
fn turn(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Whether `point` is in the convex `hull` of [`convex_hull`] or on its edge.
/// A hull of fewer than three corners has no inside.
fn in_hull(hull: &[[f64; 2]], point: [f64; 2]) -> bool {
    hull.len() >= 3
        && (0..hull.len()).all(|i| turn(hull[i], hull[(i + 1) % hull.len()], point) >= 0.0)
}

/// The disc of the term `coefficients` less `mean`, `side` texels square, on a
/// ramp from `-end` (blue) through `0` (pale grey) to `end` (red): opaque in
/// `hull`, at [`OUTSIDE_HULL_STRENGTH`] outside it, and clear outside the
/// disc.
fn disc_image(
    coefficients: [f32; 3],
    mean: f64,
    end: f64,
    hull: &[[f64; 2]],
    side: usize,
) -> egui::ColorImage {
    let across = |k: usize| (2.0 * k as f64 + 1.0) / side as f64 - 1.0;
    let pixels = (0..side * side)
        .map(|k| {
            let at = [across(k % side), -across(k / side)];
            let Some(direction) = direction_at(at) else {
                return egui::Color32::TRANSPARENT;
            };
            let shade = view_direction_term_stops(coefficients, direction) - mean;
            let colour = shade_colour(shade, end);
            if in_hull(hull, at) {
                colour
            } else {
                colour.gamma_multiply(OUTSIDE_HULL_STRENGTH)
            }
        })
        .collect();
    egui::ColorImage::new([side, side], pixels)
}

/// The colour of `shade` stops on the ramp whose ends are `-end` and `end`:
/// the middle of the ramp where the ends are both `0`.
pub(super) fn shade_colour(shade: f64, end: f64) -> egui::Color32 {
    let along = if end > 0.0 { shade / end } else { 0.0 };
    ramp(along as f32, -1.0, 1.0, &DIVERGING_COLORMAP)
}

/// `stops` with its sign, to two decimals: `+0.12`, `−0.40`, `0.00`.
pub(super) fn signed_stops(stops: f64) -> String {
    let text = format!("{:.2}", stops.abs());
    match (text.as_str(), stops < 0.0) {
        ("0.00", _) => text,
        (_, true) => format!("\u{2212}{text}"),
        (_, false) => format!("+{text}"),
    }
}

/// The picture's disc as uploaded, with what its scale's ends stand for.
/// `None` for a track with no term, whose disc has no shade.
pub(super) struct DrawnDisc(Option<(egui::TextureHandle, f64)>);

impl DrawnDisc {
    /// The disc of `view`, uploaded.
    pub(super) fn of(ctx: &egui::Context, view: &TermView) -> Self {
        Self(view.term.map(|term| {
            let end = largest_shade(term, view.zero());
            let image = disc_image(term, view.zero(), end, &view.hull(), DISC_TEXELS);
            let options = egui::TextureOptions::LINEAR;
            (ctx.load_texture("view_direction_term", image, options), end)
        }))
    }

    /// What the ends of the disc's scale stand for, in stops: `None` for a
    /// disc with no shade.
    fn end(&self) -> Option<f64> {
        self.0.as_ref().map(|&(_, end)| end)
    }
}

/// Draw the picture of `view` with its scale beside it, or below it where the
/// panel has no room beside it for the scale's texts, each on one line. The
/// marks of the observations of `hovered`, an image, are enlarged. `on_mark` is
/// handed each mark's observation and response, for the caller to read its
/// hover and its clicks as its row's.
pub(super) fn show_picture(
    ui: &mut egui::Ui,
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    view: &TermView,
    disc: &DrawnDisc,
    hovered: Option<usize>,
    mut on_mark: impl FnMut(&egui::Ui, usize, &egui::Response),
) {
    let scale = Scale::of(ui, view, disc);
    let beside = scale.as_ref().is_none_or(|scale| {
        let needed = PICTURE_SIDE + ui.spacing().item_spacing.x + scale.width(ui);
        needed <= ui.available_width()
    });
    let draw = |ui: &mut egui::Ui| {
        let (rect, picture) =
            ui.allocate_exact_size(egui::Vec2::splat(PICTURE_SIDE), egui::Sense::hover());
        picture.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, PICTURE_NAME));
        picture.on_hover_text(format!(
            "{DIRECTIONS_HOVER} {} {MARKS_HOVER}",
            view.colour_hover()
        ));
        paint_disc(ui, rect, disc);
        let mut marks = Vec::new();
        for mark in view.marks() {
            let [x, y] = mark.at.map(|a| a as f32 * DISC_RADIUS);
            let at = rect.center() + egui::vec2(x, -y);
            let image = track.observations[mark.observation].image as usize;
            let name = (recon.image_set.images.get(image))
                .map_or_else(|| format!("#{image}"), |image| image.name.clone());
            let response = ui.interact(
                egui::Rect::from_center_size(at, egui::Vec2::splat(MARK_HIT_SIDE)),
                ui.scope_id()
                    .with(("view_direction_mark", mark.observation)),
                egui::Sense::click(),
            );
            let label = view.mark_name(mark.observation, image, &name);
            response.widget_info(|| {
                egui::WidgetInfo::labeled(egui::Role::Button, true, label.as_str())
            });
            on_mark(ui, mark.observation, &response);
            let enlarged = response.hovered() || hovered == Some(image);
            response.on_hover_ui(|ui| {
                ui.label(egui::RichText::new(&name).strong());
                for line in view.mark_lines(mark.observation) {
                    ui.label(line);
                }
            });
            marks.push((mark, at, enlarged));
        }
        // The enlarged marks last, so that no other covers them.
        marks.sort_by_key(|&(_, _, enlarged)| enlarged);
        for (mark, at, enlarged) in marks {
            let fill = mark.fill(disc.end());
            paint_mark(ui.painter(), rect.center(), at, &mark, fill, enlarged);
        }
        if let Some(scale) = scale {
            ui.vertical(|ui| {
                if beside {
                    // Level with the top of the disc.
                    ui.add_space(PICTURE_SIDE / 2.0 - DISC_RADIUS);
                }
                scale.show(ui);
            });
        }
    };
    if beside {
        ui.horizontal_top(draw);
    } else {
        ui.vertical(draw);
    }
}

/// The disc in `rect`: its shade, or a plain fill for a track with no term,
/// the rings at 30° and 60°, the rim, and the patch's two axes in the corner.
fn paint_disc(ui: &egui::Ui, rect: egui::Rect, disc: &DrawnDisc) {
    let (painter, centre) = (ui.painter(), rect.center());
    match &disc.0 {
        Some((texture, _)) => {
            painter.image(
                texture.id(),
                egui::Rect::from_center_size(centre, egui::Vec2::splat(2.0 * DISC_RADIUS)),
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }
        None => {
            painter.circle_filled(centre, DISC_RADIUS, ui.visuals().faint_bg_color);
        }
    }
    let line = egui::Stroke::new(1.0_f32, egui::Color32::from_gray(128));
    for ring in [1.0 / 3.0, 2.0 / 3.0, 1.0] {
        painter.circle_stroke(centre, ring * DISC_RADIUS, line);
    }
    // The axes, in the corner the disc leaves free.
    let ink = egui::Stroke::new(1.0_f32, ui.visuals().text_color());
    let from = rect.left_bottom() + egui::vec2(4.0, -4.0);
    let font = egui::TextStyle::Small.resolve(ui.style());
    for (axis, name, anchor) in [
        (egui::vec2(12.0, 0.0), "u", egui::Align2::LEFT_CENTER),
        (egui::vec2(0.0, -12.0), "v", egui::Align2::CENTER_BOTTOM),
    ] {
        painter.line_segment([from, from + axis], ink);
        painter.text(
            from + axis + axis.normalized(),
            anchor,
            name,
            font.clone(),
            ink.color,
        );
    }
}

/// One mark at `at`, on the disc centred at `centre`: a circle, or for a view
/// from behind the patch a triangle that points away from the centre; filled
/// with `fill` ([`Mark::fill`]), and empty without one; fainter for a row that
/// is not `in`. A dark edge keeps it apart from any shade under it.
fn paint_mark(
    painter: &egui::Painter,
    centre: egui::Pos2,
    at: egui::Pos2,
    mark: &Mark,
    fill: Option<egui::Color32>,
    enlarged: bool,
) {
    let radius = if enlarged {
        HOVERED_MARK_RADIUS
    } else {
        MARK_RADIUS
    };
    let strength = if mark.kept || enlarged {
        1.0
    } else {
        NOT_IN_STRENGTH
    };
    let ink = fill.unwrap_or(MARK_FILL).gamma_multiply(strength);
    let edge = MARK_EDGE.gamma_multiply(strength);
    // An empty mark is a yellow line on a wider dark one, and a filled one a
    // shape of its colour with a dark line around it.
    let strokes: &[(f32, egui::Color32)] = if fill.is_some() {
        &[(1.5, edge)]
    } else {
        &[(4.0, edge), (1.5, ink)]
    };
    let fill = fill.map_or(egui::Color32::TRANSPARENT, |_| ink);
    for (k, &(width, colour)) in strokes.iter().enumerate() {
        let fill = if k == 0 {
            fill
        } else {
            egui::Color32::TRANSPARENT
        };
        let stroke = egui::Stroke::new(width, colour);
        if mark.behind {
            let out = (at - centre).normalized();
            let corners = [0.0, 2.0, 4.0].map(|k| {
                let turned = egui::emath::Rot2::from_angle(k * std::f32::consts::PI / 3.0) * out;
                at + turned * radius * 1.3
            });
            painter.add(egui::Shape::convex_polygon(corners.to_vec(), fill, stroke));
        } else {
            painter.circle(at, radius, fill, stroke);
        }
    }
}

/// The scale of the disc: the ramp, from the largest shade down to its
/// opposite, with what its ends and its middle stand for, each laid out on one
/// line whatever the panel's width.
struct Scale([Arc<egui::Galley>; 3]);

impl Scale {
    /// The size of the ramp's bar, in points.
    const BAR: egui::Vec2 = egui::vec2(10.0, 100.0);

    /// The scale of `disc`, the disc of `view`: `None` for a track with no
    /// term, which has none.
    fn of(ui: &egui::Ui, view: &TermView, disc: &DrawnDisc) -> Option<Self> {
        let (_, end) = disc.0.as_ref()?;
        let zero = match view.mean {
            Some(_) => "0, the mean of the views",
            None => "0, the term's zero",
        };
        let texts = [
            format!("{} stops", signed_stops(*end)),
            zero.to_string(),
            format!("{} stops", signed_stops(-end)),
        ];
        Some(Self(texts.map(|text| {
            egui::WidgetText::from(text).into_galley(
                ui,
                Some(egui::TextWrapMode::Extend),
                f32::INFINITY,
                egui::TextStyle::Body,
            )
        })))
    }

    /// The width the scale takes in `ui`.
    fn width(&self, ui: &egui::Ui) -> f32 {
        let texts = self.0.iter().map(|text| text.size().x);
        Self::BAR.x + ui.spacing().item_spacing.x + texts.fold(0.0, f32::max)
    }

    /// Draw the scale.
    fn show(self, ui: &mut egui::Ui) {
        ui.horizontal_top(|ui| {
            let height = Self::BAR.y;
            let (bar, _) = ui.allocate_exact_size(Self::BAR, egui::Sense::hover());
            let steps = 40;
            for i in 0..steps {
                let along = |i: usize| bar.top() + height * i as f32 / steps as f32;
                ui.painter().rect_filled(
                    egui::Rect::from_x_y_ranges(bar.x_range(), along(i)..=along(i + 1)),
                    0.0,
                    shade_colour(1.0 - 2.0 * (i as f64 + 0.5) / steps as f64, 1.0),
                );
            }
            ui.vertical(|ui| {
                let row = ui.text_style_height(&egui::TextStyle::Body);
                let between = (height - 3.0 * row) / 2.0 - 2.0 * ui.spacing().item_spacing.y;
                let [largest, zero, smallest] = self.0;
                ui.label(largest);
                ui.add_space(between.max(0.0));
                ui.label(zero);
                ui.add_space(between.max(0.0));
                ui.label(smallest);
            });
        });
    }
}

#[cfg(test)]
mod tests;
