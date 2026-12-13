// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bench in the viewer: every step on a node's bench, as a version of that
//! node.
//!
//! See `specs/gui/bench.md`. The bench itself and every step over it are
//! `sfmtool_core::bench` -- a value and pure functions, with no history in them (`specs/core/bench/bench.md`).
//! What this module adds is the three
//! things a window needs: the version each step is pushed as, the Action Log
//! row it writes, and, for the steps that read photographs, the background
//! task they run in. The evaluation that keeps every track's measurements
//! current is not a step and pushes no version; it is [`live`].
//!
//! Every method here has the same five moves, which is the shape
//! [`crate::state::edits`] set for a point edit:
//!
//! 1. refuse while the node is busy, and find the node,
//! 2. read the bench at the node's cursor,
//! 3. call the core function, which hands back the next value and a report,
//! 4. push one version -- [`crate::document::History::push_bench`] for every
//!    step but the commit, which states both halves with `push_pair`,
//! 5. record one Action Log row, of kind [`Kind::Bench`] for every step but
//!    the commit, whose row is an `Edit` because it is one.
//!
//! **A step that changes nothing pushes no version**, and says so instead:
//! setting the verdict an observation already has, dragging a patch to the pixel
//! it already sits under, painting the verdicts the track already carries. The
//! contract is one for every step (`no_effect` below, `specs/gui/bench.md`
//! § "The wire"): the history is left alone, one Action Log row of kind
//! [`Kind::Bench`] records the step's own no-effect sentence, and the caller
//! gets that sentence back beside the version the node still stands at.
//! Deciding *whether* a step had an effect is core's, with a tolerance in the
//! units of the value, because a pixel's round trip through a patch's plane does
//! not return bit for bit.

use std::sync::Arc;
use std::time::Instant;

use sfmtool_core::bench::{
    self, Bench, BenchItem, ClusterSeed, CreateTrackOptions, EditableTrack, EvaluateOptions,
    FiniteDifferenceOptions, FitOptions, GeometrySearchOptions, GrownPlaneNormalOptions,
    ImageDeletion, ItemId, MaskedPlaneNormalOptions, NormalError, NormalEstimate, Observation,
    ObservationSeed, PairwiseFlowNormalOptions, PieceLayout, Provenance, SearchOptions, Stage,
    StageKind, Thresholds, Verdict,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::features::kdforest::ImageKeypoints;
use sfmtool_core::readable::Readable;
use sfmtool_core::EditedReconstruction;

use crate::action_log::{version_step_text, Kind};
use crate::background::{Finished, Job, Operation};
use crate::click::{Click, RowClick};
use crate::progress::Detail;
use crate::scene::{ImageRef, PointRef, ReconId, SceneNode};
use crate::state::edits::{note_region_reads, version_before, DECODE_AND_STEP};
use crate::state::AppState;

pub(crate) mod geometry;
pub(crate) mod live;
pub(crate) mod masked_plane_states;
pub(crate) mod measurement;
pub(crate) mod nearby_tracks;
pub(crate) mod surface_tiling;
pub(crate) mod track_at_pixel;
pub(crate) mod viewed;

#[cfg(test)]
pub(crate) mod tests;

pub(crate) use geometry::PatchEdit;

/// The bench's colours, one per verdict, in a hue no other layer uses.
///
/// Here rather than in either panel because both draw the same track: the Image
/// Detail panel's bench layer marks it in each photograph
/// (`specs/gui/multi-panel-image-browser.md` § "The bench layer") and the 3D
/// viewer draws its patch frame where it stands in the world
/// ([`crate::viewer_3d::bench_track`]). The overlays around them draw the
/// reconstruction in greens, greys and the colormaps; the bench is violet
/// throughout, so what is committed and what is being considered are never
/// confused at a glance -- and one violet cannot mean `in` in one panel and
/// something else in the other.
pub(crate) const IN_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 92, 246);
/// [`IN_COLOR`]'s companion for an observation the track does not keep.
pub(crate) const OUT_COLOR: egui::Color32 = egui::Color32::from_rgb(130, 104, 150);

/// What a step refused on a view-only bench set out to do, which decides what
/// [`view_only_sentence`] tells the person to do once the reconstruction is
/// converted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ViewOnlyStep {
    /// A step on a track put on the bench from a point. The conversion leaves
    /// the item without a patch frame, and putting its point on the bench again
    /// rebuilds it with the one the point then carries
    /// (`AppState::rebuilt_with_patch_frame`).
    Track,
    /// Starting a cluster at a pixel, which put nothing on the bench.
    NewCluster,
    /// Starting a measurement at a pixel, which put nothing on the bench.
    NewMeasurement,
    /// An edit of a measurement item: its label, its stated distance or an
    /// endpoint. The conversion leaves the item on the bench as it is, and it
    /// takes the edit once the bench is editable.
    MeasurementEdit,
    /// Committing a measurement item, which the conversion leaves on the
    /// bench as it is.
    MeasurementCommit,
}

impl ViewOnlyStep {
    /// The sentence's closing clause, after "then".
    fn retry(self) -> &'static str {
        match self {
            Self::Track => "put the point on the bench again",
            Self::NewCluster => "start the cluster again",
            Self::NewMeasurement => "start the measurement again",
            Self::MeasurementEdit => "edit the measurement again",
            Self::MeasurementCommit => "commit the measurement again",
        }
    }
}

/// The sentence that refuses `step` on the `sift_files` node called `label`,
/// and greys every control that offers it.
///
/// It names the one remedy, Convert to Embedded Patches, by its menu entry and
/// by its MCP tool, and what to do after it, which depends on the step
/// ([`ViewOnlyStep`]).
pub(crate) fn view_only_sentence(label: &str, step: ViewOnlyStep) -> String {
    format!(
        "Bench editing needs embedded patches, and {label} keeps its patches in .sift files \
         (sift_files), so its bench is view-only. Convert it with Convert to Embedded Patches \
         (the reconstruction's menu in the Scene panel, or convert_to_embedded_patches), then \
         {}.",
        step.retry()
    )
}

/// The refusal `why` of a step that logs its own refusals, as the step's
/// failed row says it: led by `lead`, the step's opening (`"Cannot fit pt3d_7: "`),
/// unless it already opens with `stem`, the start every sentence of that step
/// shares.
///
/// Such a step's row is written by the step, so the MCP drain writes none, and
/// it is the one row that says what was refused. A refusal it hands on from a
/// gate it shares with every edit -- the busy sentence, a view-only bench, no
/// item of that label -- names the node or the item but not the step, so it
/// is led here. A refusal the step worded itself already opens with `stem`
/// and is kept as it is.
fn led(lead: &str, stem: &str, why: String) -> String {
    if why.starts_with(stem) {
        why
    } else {
        format!("{lead}{why}")
    }
}

/// The distance from `pos` to the segment `a`-`b`, in panel px.
///
/// Here rather than in either panel because both bench layers measure an edge's
/// reach with it: the Image Detail layer against the projected boundary's
/// polyline, and the 3D viewer's against the square's four chords.
pub(crate) fn distance_to_segment(a: egui::Pos2, b: egui::Pos2, pos: egui::Pos2) -> f32 {
    let along = b - a;
    let length_sq = along.length_sq();
    if length_sq <= f32::EPSILON {
        return (pos - a).length();
    }
    let t = ((pos - a).dot(along) / length_sq).clamp(0.0, 1.0);
    (pos - (a + along * t)).length()
}

/// The resize cursor an edge running in `direction` on screen asks for.
///
/// An edge moves **across itself**, so the cursor names the perpendicular and
/// not the edge: a near-horizontal edge is moved up and down, so it takes the
/// vertical resize cursor, and a near-vertical one takes the horizontal. The
/// diagonals read the same way, which is what makes them the other two and not
/// the edge's own slope: the raster's `y` runs downward, so an edge sloping down
/// to the right lies north-west to south-east and is moved north-east to
/// south-west. Shared by both bench layers, because what names the cursor is
/// where the edge is on the screen and not which panel drew it.
pub(crate) fn resize_cursor(direction: egui::Vec2) -> egui::CursorIcon {
    if direction.length_sq() <= f32::EPSILON {
        return egui::CursorIcon::Move;
    }
    let mut angle = direction.y.atan2(direction.x).to_degrees();
    angle = angle.rem_euclid(180.0);
    match angle {
        a if a < 22.5 || a >= 157.5 => egui::CursorIcon::ResizeVertical,
        a if a < 67.5 => egui::CursorIcon::ResizeNeSw,
        a if a < 112.5 => egui::CursorIcon::ResizeHorizontal,
        _ => egui::CursorIcon::ResizeNwSe,
    }
}

/// The colour one verdict is drawn in, wherever it is drawn.
pub(crate) fn verdict_color(verdict: Verdict) -> egui::Color32 {
    match verdict {
        Verdict::In => IN_COLOR,
        Verdict::Out => OUT_COLOR,
    }
}

/// Constellation size a search asks for when nobody names a radius.
///
/// Fifty, which is the size the query's own radius rule is stated at: the share
/// of found images whose warp places the truth within a few pixels falls away
/// sharply above it, because the affine is the first-order approximation of a
/// homography about the patch centre and the term it drops grows with the patch
/// (`specs/core/features/kdf-constellation-query.md`).
const SEARCH_TARGET_FEATURES: usize = 50;

/// Where a seed's position and shape come from.
///
/// One enum for the two steps that seed an observation, because a caller
/// arrives holding one of three things and the step should not care which: a
/// pixel with nothing else, a pixel with a size or a shape read at it, or a
/// `.sift` feature, which carries its own position and its own keypoint frame.
///
/// [`Seed::Pixel`] with no radius is "I have no shape to give you, use the one
/// you have": the viewer's own patch radius for that image when a cluster is
/// being started, and the track's reference shape when an observation is being
/// added to one. That is what a right-click in the Image Detail panel means,
/// and it is why the two cases are one variant rather than two.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Seed {
    /// A pixel someone pointed at, with the patch's half-width in that image's
    /// own pixels where the caller named one.
    Pixel {
        /// Where, in source-image px.
        pixel: [f64; 2],
        /// The patch's half-width in px, or `None` for the shape the step
        /// already has.
        radius_px: Option<f64>,
    },
    /// A pixel with the affine shape read at it: the detector's canonical
    /// keypoint frame mapped onto this image's pixels, which is the convention
    /// [`sfmtool_core::bench::ClusterMeasurement::seed_shape`] states.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    Affine {
        /// Where, in source-image px.
        pixel: [f64; 2],
        /// Keypoint-frame units to this image's pixels.
        shape: [[f64; 2]; 2],
    },
    /// A `.sift` feature of the image, by its index in that file.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    Feature {
        /// The feature's index in its image's `.sift` file.
        feature: u32,
    },
}

/// The point a commit wrote, in the version the commit produced.
///
/// One row is the whole of what a commit adds to the reconstruction, and it is
/// what the commit selects and what the wire reports -- its index and the
/// portable id minted for it. Carried back from the step rather than looked up
/// afterwards, because "the point this commit wrote" is not a question the
/// value can be asked once the version has landed -- a replacement takes a new
/// index and deletes the one it replaced, and a creation takes whatever index
/// the overlay had free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Committed {
    /// The index the written point holds in the new version, or the point that
    /// already held the track where the commit wrote nothing.
    pub(crate) point: u32,
    /// The index it replaced, now deleted, or `None` where the commit created a
    /// point instead or wrote nothing at all.
    pub(crate) replaced: Option<u32>,
    /// Whether a version was pushed. False where the point already held exactly
    /// this track, which is the commit that has no effect.
    pub(crate) changed: bool,
}

/// A [`Seed`] with its `.sift` row read, if it named one, and its pixel brought
/// inside the photograph.
struct SeededAt {
    /// Where the observation goes, in source-image px.
    pixel: [f64; 2],
    /// The keypoint-frame shape the caller supplied, or `None` for the step's
    /// own.
    shape: Option<[[f64; 2]; 2]>,
    /// The feature it came from, which is what the provenance records.
    feature: Option<u32>,
    /// The pixel that was asked for, when it sat off the photograph and was
    /// brought inside it.
    clamped_from: Option<[f64; 2]>,
}

/// What one seeding step put on the bench, and where.
///
/// The label is the handle every later call uses -- the item a cluster was made
/// as, or the item an observation was added to -- and the two pixels are the
/// clamp: where the observation went, and where the caller asked for it when
/// those differ.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Seeded {
    /// The item the step made, or the one it added to.
    pub(crate) label: String,
    /// The pixel the observation was seeded at.
    pub(crate) pixel: [f64; 2],
    /// The pixel that was asked for, when the clamp moved it.
    pub(crate) clamped_from: Option<[f64; 2]>,
}

/// What putting one point on the bench left
/// ([`AppState::put_points_on_bench`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PutPoint {
    /// The label of the point's item: the one the step put on, or the one
    /// already on the bench from that point.
    pub(crate) label: String,
    /// Whether the step put that item on or rebuilt it, rather than finding it
    /// on the bench as it was.
    pub(crate) made: bool,
}

/// What one patch edit did, as much of it as a reply needs.
///
/// The core reports are five different shapes and a caller outside this module
/// wants three facts out of all of them: whether a version was pushed, the pixel
/// the gesture ended at, and whether that pixel had to be brought inside the
/// photograph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PatchEdited {
    /// Whether the edit had an effect and so pushed a version.
    pub(crate) changed: bool,
    /// The pixel the gesture landed on, for the three edits that name one.
    pub(crate) pixel: Option<[f64; 2]>,
    /// The pixel that was asked for, when the clamp moved it.
    pub(crate) clamped_from: Option<[f64; 2]>,
}

/// The sentence a clamped pixel adds to a step's own, or nothing for a pixel
/// that named a place on the photograph.
///
/// One wording for every step, because a person reading two rows of the Action
/// Log should not have to work out that they say the same thing.
fn clamp_note(clamped_from: Option<[f64; 2]>, landed: [f64; 2]) -> String {
    match clamped_from {
        Some(asked) => format!(
            ", clamped to the photograph from ({:.1}, {:.1}) to ({:.1}, {:.1})",
            asked[0], asked[1], landed[0], landed[1]
        ),
        None => String::new(),
    }
}

/// What Track View edits while its *Edit* box is ticked: one item on one
/// node's bench, held in [`AppState::focused_item`].
///
/// At most one in the viewer, and not part of any version: focusing and
/// unfocusing push none, and an undo neither restores one nor is spent on one
/// (`specs/gui/bench.md` § "The focused item"). The item is named by its
/// [`ItemId`] rather than its label, so a rename keeps it focused. Every step
/// here still takes a label, and a panel or the wire passes the focused item's
/// ([`AppState::focused_item_label`]) when the caller named none, which keeps
/// the "which track" question in one place rather than inside each step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FocusedItem {
    /// The node whose bench holds the item.
    pub(crate) node: ReconId,
    /// The item, by the ID a rename keeps.
    pub(crate) item: ItemId,
}

/// The Action Log run the focus rows fold into.
const FOCUS_RUN: &str = "edited item";

/// Where one observation sits, and with what shape.
///
/// One rule in one place, because everything that draws or names a sighting
/// draws the same answer: the Image Detail bench layer puts its mark there, a
/// Track View row click asks that panel to reveal it, the Track View tile is
/// cut around it, and the wire reports it. A mark, a row, a tile and a reply
/// are one observation, so they cannot be allowed to disagree about where it
/// is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ObservationSite {
    /// Where, in that image's own pixels.
    pub(crate) pixel: [f64; 2],
    /// The affine shape read at it -- keypoint-frame units to this image's
    /// pixels -- where the cluster slot carries one. `None` for an observation
    /// that has only a track-stage keypoint, whose shape is the patch's.
    pub(crate) shape: Option<[[f64; 2]; 2]>,
}

/// Where an observation currently is: the keypoint a track-stage measurement
/// carries, else the cluster stage's refined position or the seed it started
/// from, else nothing.
///
/// The same order the evaluation's own seeding uses
/// (`sfmtool_core::bench::evaluate`) -- the measured position wins over the
/// seed -- so a fresh observation, which has only a seed, is drawn and reported
/// where the step that proposed it put it rather than nowhere.
pub(crate) fn observation_site(observation: &Observation) -> Option<ObservationSite> {
    Some(ObservationSite {
        pixel: observation.site()?,
        shape: observation.shape(),
    })
}

/// [`observation_site`]'s pixel, in the panel's own `f32`.
pub(crate) fn observation_pixel(observation: &Observation) -> Option<[f32; 2]> {
    let site = observation_site(observation)?;
    Some([site.pixel[0] as f32, site.pixel[1] as f32])
}

/// Which observations of one bench track are selected: Track View's
/// highlighted rows, held in [`AppState::bench_rows`].
///
/// Kept in the state rather than in the panel so that everything that reads or
/// sets the rows reads or sets one value. The panel's row clicks, a click on a
/// mark in either bench layer and the wire's `select_bench_observations` all
/// write it; *Split off N rows*, the 3D figure's enlarged mark and
/// `get_bench_track`'s `selected_observations` all read it.
///
/// It names the track it belongs to by [`ItemId`], so a rename keeps it, and
/// it counts only while that track is the focused item: the rows are
/// observation indexes, and another track's observations are not these. A
/// change of focused item clears it, and so does a move of the cursor, since
/// the version it lands on may hold a different list of observations for the
/// same item. Deleting an image carries it across the renumbering the delete
/// makes ([`AppState::follow_bench_rows`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BenchRows {
    /// The node whose bench holds the track.
    pub(crate) recon: ReconId,
    /// The track.
    pub(crate) item: ItemId,
    /// The selected observations, by position in the track's list, ascending
    /// and without repeats.
    pub(crate) observations: Vec<usize>,
    /// G12's anchor: the observation of the last row clicked or Ctrl-clicked,
    /// which a Shift-click selects the range from. `None` after the wire's
    /// `select_bench_observations`, which clicks no row.
    pub(crate) anchor: Option<usize>,
}

impl AppState {
    /// The focused item, if one is.
    pub(crate) fn focused_item(&self) -> Option<&FocusedItem> {
        self.focused_item.as_ref()
    }

    /// The label the focused item carries on `id`'s bench at the cursor, or
    /// `None` when nothing is focused, the focused item is on another node, or
    /// it is not on that bench at the cursor.
    ///
    /// What a panel or a wire call that names no item acts on.
    pub(crate) fn focused_item_label(&self, id: ReconId) -> Option<&str> {
        let focused = self.focused_item.filter(|focused| focused.node == id)?;
        self.bench(id)?.label_of(focused.item)
    }

    /// Focus the item called `label` on `id`'s bench: what ticking Track
    /// View's *Edit* box over a point already on the bench does, a Scene tree
    /// double-click on a Bench row, and the wire's `focus_bench_item`.
    ///
    /// Pushes no version, and is not refused while a background task holds
    /// the node, since it changes nothing on the bench. It writes one
    /// `Selection` row, `Editing {label}`; an item already focused writes a
    /// no-effect row instead. A focused item on another node is unfocused,
    /// since there is one for the viewer.
    ///
    /// The item's node is selected with it, and its origin when that resolves
    /// at the cursor, or else the point selection is cleared
    /// ([`Self::select_focused_item`]). Those selection changes write no rows
    /// of their own: the `Editing` row is the one gesture.
    pub(crate) fn focus_bench_item(&mut self, id: ReconId, label: &str) -> Result<(), String> {
        let bench = self.bench(id).ok_or(crate::state::NOT_LOADED)?;
        let item = bench
            .id(label)
            .ok_or_else(|| format!("Nothing on the bench is called {label}."))?;
        let next = FocusedItem { node: id, item };
        if self.focused_item == Some(next) {
            self.action_log.record(
                Kind::Selection,
                format!("Editing {label}: no effect, it is being edited already"),
            );
            return Ok(());
        }
        self.set_focused_item(Some(next));
        self.select_focused_item();
        self.action_log
            .record_run(Kind::Selection, FOCUS_RUN, format!("Editing {label}"));
        Ok(())
    }

    /// Leave no item focused, every item staying on its bench: what clearing
    /// Track View's *Edit* box does, a Ctrl-click on the focused item's Bench
    /// row ([`Self::click_bench_item`]), and the wire's `unfocus_bench_item`.
    ///
    /// Pushes no version and writes one `Selection` row, `Stopped editing
    /// {label}`; with nothing focused it writes a no-effect row instead. The
    /// item's origin is selected when it resolves at the cursor, and otherwise
    /// the point selection is cleared; the node stays selected. Neither
    /// writes a row of its own.
    pub(crate) fn unfocus_bench_item(&mut self) {
        if self.focused_item.is_none() {
            self.action_log.record(
                Kind::Selection,
                "Stopped editing: no effect, no item is being edited",
            );
            return;
        }
        // A measurement item leaves the point selection alone, and its origin
        // is the selected measurement already.
        let left = self.left_origin();
        self.leave_focused_item();
        if let Some(origin) = left {
            self.select_left_origin(origin);
        }
    }

    /// The point selection unfocusing the focused item leaves: `Some` of its
    /// origin as it resolves now, or of no point, when the focused item is a
    /// track; `None` when it is a measurement, which leaves the point
    /// selection alone, or when nothing is focused.
    fn left_origin(&self) -> Option<Option<PointRef>> {
        (self.focused_item_kind() == Some(sfmtool_core::bench::ItemKind::Track))
            .then(|| self.focused_origin())
    }

    /// Unfocus the focused item and write its `Stopped editing` row, leaving
    /// the selection alone: what a selection that moves away from the item
    /// does, since the selection is what that gesture made it.
    pub(crate) fn leave_focused_item(&mut self) {
        let Some(focused) = self.focused_item else {
            return;
        };
        let text = match self.focused_item_label(focused.node) {
            Some(label) => format!("Stopped editing {label}"),
            None => "Stopped editing".to_string(),
        };
        self.set_focused_item(None);
        self.action_log.record_run(Kind::Selection, FOCUS_RUN, text);
    }

    /// The selection an unfocus leaves: `origin`, the unfocused item's origin
    /// as it resolved before the item was unfocused (or discarded), or no
    /// point when it had none. Writes no row.
    fn select_left_origin(&mut self, origin: Option<PointRef>) {
        self.action_log.mute();
        match origin {
            Some(point) => self.select_point(point),
            None => self.selected_point = None,
        }
        self.action_log.unmute();
    }

    /// The focused item's origin followed to the cursor, as a point of the
    /// item's node, or `None` when nothing is focused, the item has no origin,
    /// or the point it names is gone.
    ///
    /// What the selection rules compare a point selection with: while an item
    /// is focused, the selected point is this or nothing.
    pub(crate) fn focused_origin(&self) -> Option<PointRef> {
        let focused = self.focused_item?;
        let node = self.node(focused.node)?;
        let bench = node.history.current_bench();
        let track = bench.track(bench.label_of(focused.item)?)?;
        let point = self.resolved_origin(node, track)?;
        Some(PointRef::new(focused.node, point as usize))
    }

    /// Select what the focused item stands for: its node, and its origin when
    /// that resolves at the cursor, or no point. A selected image stays when
    /// it belongs to the node. Writes no row.
    ///
    /// The focused item is set before this is called, so the selection rules
    /// in [`AppState::select_point`] and [`AppState::select_recon`] see the
    /// origin as the focused item's and keep it focused.
    fn select_focused_item(&mut self) {
        let Some(focused) = self.focused_item else {
            return;
        };
        self.action_log.mute();
        if self.selected_recon != Some(focused.node) {
            self.select_recon(focused.node);
        }
        // A measurement item selects its origin, the stored measurement, or
        // none, and leaves the point selection alone.
        if self.focused_item_kind() == Some(sfmtool_core::bench::ItemKind::Measurement) {
            match self.focused_measurement_origin() {
                Some(origin) => self.select_measurement(origin),
                None => {
                    self.selected_measurement = None;
                    self.selected_endpoint = None;
                }
            }
        } else {
            match self.focused_origin() {
                Some(origin) => self.select_point(origin),
                None => self.selected_point = None,
            }
        }
        self.action_log.unmute();
    }

    /// Focus the item called `label` on `id`'s bench and write no row: what a
    /// step that puts an item on the bench does after it, since the step's own
    /// row says what happened. The item's node and origin are selected as
    /// [`Self::focus_bench_item`] selects them.
    pub(crate) fn focus_put_item(&mut self, id: ReconId, label: &str) {
        if let Some(item) = self.bench(id).and_then(|bench| bench.id(label)) {
            self.set_focused_item(Some(FocusedItem { node: id, item }));
            self.select_focused_item();
        }
    }

    /// The most recently focused item of `kind` that is on its node's bench
    /// at the cursor, as its node and its label there: what ticking Track
    /// View's *Edit* box with no point selected focuses (a track), and
    /// Measurement View's with no measurement selected (a measurement).
    ///
    /// The first entry of [`AppState::recent_items`] of that kind that
    /// resolves, so an item discarded since it was focused is passed over for
    /// the next, and comes back when an undo puts it on the bench again.
    pub(crate) fn most_recent_item_of(
        &self,
        kind: sfmtool_core::bench::ItemKind,
    ) -> Option<(ReconId, String)> {
        self.recent_items.iter().find_map(|recent| {
            let bench = self.bench(recent.node)?;
            let label = bench.label_of(recent.item)?;
            (bench.get(label)?.kind() == kind).then(|| (recent.node, label.to_string()))
        })
    }

    /// Unfocus the focused item when it is on `id` and no longer on that
    /// node's bench at the cursor: after a discard, a clear, an undo past its
    /// put or a redo past its discard. It writes no row, since the step or the
    /// move that took the item away wrote its own, and it leaves the selection
    /// alone.
    pub(crate) fn settle_focused_item(&mut self, id: ReconId) {
        let Some(focused) = self.focused_item.filter(|focused| focused.node == id) else {
            return;
        };
        let on_bench = self
            .bench(id)
            .is_some_and(|bench| bench.label_of(focused.item).is_some());
        if !on_bench {
            self.set_focused_item(None);
        }
    }

    /// The one place the focused item changes, so the selected observations
    /// go with it: they are indexes into the item that was focused. A newly
    /// focused item moves to the front of [`AppState::recent_items`].
    pub(crate) fn set_focused_item(&mut self, next: Option<FocusedItem>) {
        if self.focused_item != next {
            self.focused_item = next;
            self.bench_rows = None;
        }
        if let Some(next) = next {
            self.recent_items.retain(|recent| *recent != next);
            self.recent_items.insert(0, next);
        }
    }

    /// Unfocus the focused item when a selection moves to `node` and the
    /// item is on another: the node rule every selection setter keeps, since
    /// the selected node is the focused item's while one is focused.
    pub(crate) fn unfocus_off_node(&mut self, node: ReconId) {
        if self
            .focused_item
            .is_some_and(|focused| focused.node != node)
        {
            self.leave_focused_item();
        }
    }

    /// The selected observations of the track called `label` on `id`'s bench,
    /// ascending. Empty unless that track is the focused item and the selection
    /// was made on it.
    pub(crate) fn selected_bench_observations(&self, id: ReconId, label: &str) -> &[usize] {
        self.bench_rows_of(id, label)
            .map_or(&[], |rows| rows.observations.as_slice())
    }

    /// The row selection of the track called `label` on `id`'s bench, when
    /// that track is the focused item and the selection was made on it.
    fn bench_rows_of(&self, id: ReconId, label: &str) -> Option<&BenchRows> {
        let rows = self.bench_rows.as_ref()?;
        let item = self.bench(id).and_then(|bench| bench.id(label));
        let focused = self
            .focused_item
            .filter(|focused| focused.node == id)
            .map(|focused| focused.item);
        if rows.recon != id || item.is_none() || item != Some(rows.item) || item != focused {
            return None;
        }
        Some(rows)
    }

    /// The one selected observation of `label`'s track on `id`'s bench, when
    /// exactly one is selected.
    ///
    /// What the 3D viewer's bench figure draws larger, so a row picked in Track
    /// View can be found in the world and a mark picked there can be seen to be
    /// that row. A selection of several rows names no single mark.
    pub(crate) fn selected_bench_observation(&self, id: ReconId, label: &str) -> Option<usize> {
        match self.selected_bench_observations(id, label) {
            [one] => Some(*one),
            _ => None,
        }
    }

    /// Make `observations` the selected observations of the focused track
    /// `label` on `id`'s bench, replacing whatever was selected. An empty list
    /// clears the selection.
    ///
    /// Refused for a track that is not the focused item, since the selection is
    /// Track View's and Track View shows only the focused item, and for an
    /// index past the end of the list. A change writes one `Selection` row,
    /// folded into the one before it when that was also a change of these rows,
    /// so a run of Ctrl-clicks reads as one line.
    #[cfg(any(test, feature = "mcp"))]
    pub(crate) fn select_bench_observations(
        &mut self,
        id: ReconId,
        label: &str,
        observations: &[usize],
    ) -> Result<(), String> {
        self.set_bench_rows(id, label, observations, None)
    }

    /// `select_bench_observations` with the anchor `anchor`, which is
    /// set even when the selected observations stay as they were.
    fn set_bench_rows(
        &mut self,
        id: ReconId,
        label: &str,
        observations: &[usize],
        anchor: Option<usize>,
    ) -> Result<(), String> {
        let bench = self.bench(id).ok_or(crate::state::NOT_LOADED)?;
        let track = bench
            .track(label)
            .ok_or_else(|| self.no_such_track(id, label))?;
        let item = bench.id(label).expect("the track is on the bench");
        if self.focused_item != Some(FocusedItem { node: id, item }) {
            return Err(format!(
                "{label} is not the focused item, and only the focused item has selected \
                 observations. Focus it first."
            ));
        }
        let count = track.observations.len();
        if let Some(&past) = observations.iter().find(|&&i| i >= count) {
            return Err(format!(
                "{label} has {count} observations; there is no observation {past}."
            ));
        }
        let mut chosen = observations.to_vec();
        chosen.sort_unstable();
        chosen.dedup();
        let unchanged = self.selected_bench_observations(id, label) == chosen.as_slice();
        let text = match chosen.as_slice() {
            [] => format!("Cleared the selected observations of {label}"),
            [one] => format!("Selected observation {one} of {label}"),
            many => {
                let list: Vec<String> = many.iter().map(usize::to_string).collect();
                format!("Selected observations {} of {label}", list.join(", "))
            }
        };
        self.bench_rows = Some(BenchRows {
            recon: id,
            item,
            observations: chosen,
            anchor,
        });
        if unchanged {
            return Ok(());
        }
        self.action_log
            .record_run(Kind::Selection, "bench observations", text);
        Ok(())
    }

    /// A click on one observation of the focused track `label`, as G12 says:
    /// a click selects that observation alone and a Ctrl-click adds it or takes
    /// it out, each making it the anchor; a Shift-click selects the
    /// observations from the anchor to it, in `shown`, the order Track View
    /// draws the rows in, and a Ctrl+Shift-click adds them, each leaving the
    /// anchor where it is. With no anchor, or one `shown` does not hold, the
    /// clicked observation is the anchor, so the range is that observation
    /// alone.
    ///
    /// What a Track View row click and a click on a mark of either bench layer
    /// do; a mark's click is only ever a click or a Ctrl-click. A refusal is
    /// written to the Action Log, since a click has no caller to hand it back
    /// to.
    pub(crate) fn pick_bench_observation(
        &mut self,
        id: ReconId,
        label: &str,
        observation: usize,
        click: RowClick,
        shown: &[usize],
    ) {
        let rows = self.bench_rows_of(id, label);
        let selected = rows.map_or(&[][..], |rows| rows.observations.as_slice());
        let anchor = rows.and_then(|rows| rows.anchor);
        let (chosen, anchor) = match click {
            RowClick::Select => (vec![observation], Some(observation)),
            RowClick::Toggle => {
                let mut chosen = selected.to_vec();
                match chosen.iter().position(|&r| r == observation) {
                    Some(at) => {
                        chosen.remove(at);
                    }
                    None => chosen.push(observation),
                }
                (chosen, Some(observation))
            }
            RowClick::Range | RowClick::AddRange => {
                let at = |row: usize| shown.iter().position(|&r| r == row);
                let range = match (anchor.and_then(at), at(observation)) {
                    (Some(from), Some(to)) => shown[from.min(to)..=from.max(to)].to_vec(),
                    _ => vec![observation],
                };
                let anchor = anchor.filter(|&a| at(a).is_some()).or(Some(observation));
                let mut chosen = range;
                if click == RowClick::AddRange {
                    chosen.extend_from_slice(selected);
                }
                (chosen, anchor)
            }
        };
        if let Err(why) = self.set_bench_rows(id, label, &chosen, anchor) {
            self.action_log.fail(Kind::Selection, why);
        }
    }

    /// Drop the selected observations of `id`'s bench: what a move of the
    /// cursor does, since the version it lands on may hold another list of
    /// observations for the same item.
    pub(crate) fn clear_bench_rows(&mut self, id: ReconId) {
        if self
            .bench_rows
            .as_ref()
            .is_some_and(|rows| rows.recon == id)
        {
            self.bench_rows = None;
        }
    }

    /// Carry the selected observations of `id`'s bench across the deletion of
    /// an image: each selected row goes where `deletion` moved its observation,
    /// and a row in the deleted image is deselected. A selection on an item the
    /// deletion did not move is left as it is; one on an item it discarded goes
    /// with the focus, when [`Self::settle_focused_item`] unfocuses that item.
    pub(crate) fn follow_bench_rows(&mut self, id: ReconId, deletion: &ImageDeletion) {
        let Some(rows) = self.bench_rows.as_mut().filter(|rows| rows.recon == id) else {
            return;
        };
        let Some(map) = deletion.observation_map(rows.item) else {
            return;
        };
        rows.observations = rows
            .observations
            .iter()
            .filter_map(|&row| map.get(row).copied().flatten())
            .collect();
        rows.anchor = rows.anchor.and_then(|row| map.get(row).copied().flatten());
        if rows.observations.is_empty() {
            self.bench_rows = None;
        }
    }

    /// The bench beside `id`, at that node's cursor.
    pub(crate) fn bench(&self, id: ReconId) -> Option<&Arc<Bench>> {
        Some(self.node(id)?.history.current_bench())
    }

    /// The track called `label` on `id`'s bench, at that node's cursor.
    pub(crate) fn bench_track(&self, id: ReconId, label: &str) -> Option<&Arc<EditableTrack>> {
        self.bench(id)?.track(label)
    }

    /// Why `label` names no track on `id`'s bench: it names a measurement
    /// ([`measurement::not_a_track`]), or nothing.
    fn no_such_track(&self, id: ReconId, label: &str) -> String {
        match self.bench(id).and_then(|bench| bench.measurement(label)) {
            Some(_) => measurement::not_a_track(label),
            None => format!("Nothing on the bench is called {label}."),
        }
    }

    /// Put the point `point` names on its node's bench as a track-stage
    /// editable track, and focus it: the one-point call of
    /// [`Self::put_points_on_bench`], followed by the focus.
    ///
    /// The track it put on is focused, and so is the item already on the bench
    /// when one came from that point: the person asked to work on that point,
    /// and there it is. That case pushes no version, and so is not refused
    /// while the node is busy, and its focus writes the `Editing` row
    /// ([`Self::focus_bench_item`]); a put or a rebuild writes its own row and
    /// focuses without one ([`Self::focus_put_item`]).
    pub(crate) fn put_point_on_bench(
        &mut self,
        point: PointRef,
        label: Option<&str>,
    ) -> Result<String, String> {
        let put = self
            .put_points_on_bench(point.recon, &[(point.point, label.map(str::to_string))])?
            .remove(0);
        if put.made {
            self.focus_put_item(point.recon, &put.label);
        } else {
            self.focus_bench_item(point.recon, &put.label)?;
        }
        Ok(put.label)
    }

    /// Read the patch file at `path` onto `id`'s bench as a new editable
    /// track, and focus it: what Track View's *Load Patch...* does.
    ///
    /// The track comes from
    /// [`sfmtool_core::bench::load_patch_on_bench`], with no origin, so a
    /// later commit appends a point rather than replacing the source's index.
    /// The reconstruction is untouched: this pushes one bench version, whose
    /// document half is shared with its parent, and the node's point count
    /// and dirty mark do not move. Focusing the new track leaves Edited mode
    /// showing it, with no point selected.
    ///
    /// The load's warnings are the core report's, which are also written to
    /// `progress`: they are kept in the Action Log row's detail, and the row's
    /// text counts them. A refusal or a failed read is one failed `Bench` row
    /// and no version, as any other bench step's is.
    pub(crate) fn load_patch_on_bench(
        &mut self,
        id: ReconId,
        path: &std::path::Path,
    ) -> Result<bench::LoadPatchReport, String> {
        let started = Instant::now();
        let outcome = (|| {
            let index = self.node_index(id)?;
            let node = &self.scene[index];
            if let Some(why) = self.load_patch_refusal(id) {
                return Err(format!("Cannot load a patch into {}: {why}", node.label));
            }
            let collector = crate::progress::Collector::new(true);
            let (next, _track, report) = bench::load_patch_on_bench(
                node.history.current_bench(),
                node.edited(),
                path,
                &bench::LoadPatchOptions::default(),
                &collector.progress(),
            )
            .map_err(|e| {
                format!(
                    "Cannot load patch from {} into {}: {e}",
                    path.display(),
                    node.label
                )
            })?;
            let label = next
                .entries()
                .last()
                .expect("load_patch_on_bench puts the track it returns")
                .label
                .clone();
            // The core load tells every warning to `progress`, so the
            // collector's rows hold them all.
            let detail = collector.take();
            let count = report.warnings.len();
            let text = match count {
                0 => format!("Loaded patch {label} from {}", path.display()),
                1 => format!("Loaded patch {label} from {} (1 warning)", path.display()),
                n => format!(
                    "Loaded patch {label} from {} ({n} warnings)",
                    path.display()
                ),
            };
            self.push_bench_step_reported(index, next, text, Some((started, detail)));
            self.focus_put_item(id, &label);
            Ok(report)
        })();
        if let Err(why) = &outcome {
            self.action_log.fail(Kind::Bench, why.clone());
        }
        outcome
    }

    /// Put the points `points` of `recon` on its bench as track-stage
    /// editable tracks, as one version, and focus none of them.
    ///
    /// Each entry is a point index and the label its item goes on under. The
    /// label is the entry's when it names one, and otherwise the point's
    /// portable id ([`crate::point_ids::mint`]), which is what a log row
    /// naming the item has to carry to be worth reading, and which core
    /// cannot mint because it sees one value rather than the node's version
    /// graph. Either way a label another item holds, or one an earlier entry's
    /// item took, takes core's `" (n)"` suffix.
    ///
    /// A point a track already came from keeps that track, under the label it
    /// has: no second one is put on. The one exception is an item put on the
    /// bench while the node was `sift_files`, which has no patch frame: once
    /// the point has one, the item is rebuilt from it under its own label,
    /// keeping its edits ([`Self::rebuilt_with_patch_frame`]). An entry that
    /// names a label other than the one that track has is refused, naming the
    /// label it has, rather than having the name it asked for dropped without
    /// a word: a rename is its own step, and the item's label is what every
    /// earlier version and log row calls it.
    ///
    /// A point named twice counts once. Its entries have to agree on the label
    /// where both name one, and an entry that names none takes the other's.
    ///
    /// Every entry is checked before the bench is touched, so a refusal pushes
    /// nothing: an empty list, a point the version does not hold, a label core
    /// refuses, a label refused for a point already on the bench, a point
    /// named twice under two labels, and, when anything would change, a busy
    /// node. A call in which every point is on the bench already pushes no
    /// version and writes no row, and so is not refused while the node is
    /// busy.
    ///
    /// Putting a point on the bench is allowed on a view-only bench
    /// ([`Self::bench_view_only_refusal`]): it is how the bench shows a point.
    ///
    /// A put of the viewed point ([`Self::viewed_point`]) while Track View's
    /// read-only bars ([`AppState::viewed_thresholds`]) differ from the
    /// defaults gives the new track those bars, in the same version, and the
    /// version label names them. The rows arrive pinned `in` either way, so
    /// the bars change no verdict until the rows are unpinned.
    ///
    /// The version label names each kind of change, the puts and the
    /// rebuilds, by its own sentence when there is one of that kind (`Put
    /// point 7 on the bench as <label>`, or the rebuild's) and counts it when
    /// there are more (`Put 78 points on the bench`), joining the two kinds
    /// with `, and `. Returns one
    /// [`PutPoint`] per entry, in the order of `points`.
    pub(crate) fn put_points_on_bench(
        &mut self,
        recon: ReconId,
        points: &[(u32, Option<String>)],
    ) -> Result<Vec<PutPoint>, String> {
        let index = self.node_index(recon)?;
        if points.is_empty() {
            return Err("No points to put on the bench.".to_string());
        }
        // One request per point, in the order the points are first named.
        let mut requests: Vec<(u32, Option<&str>)> = Vec::new();
        for (point, label) in points {
            let label = label.as_deref();
            match requests.iter_mut().find(|(named, _)| named == point) {
                None => requests.push((*point, label)),
                Some((_, held)) => match (*held, label) {
                    (Some(first), Some(second)) if first != second => {
                        return Err(format!(
                            "Point {point} is named twice, as {first} and as {second}; name \
                             it once."
                        ));
                    }
                    (None, Some(_)) => *held = label,
                    _ => {}
                },
            }
        }
        let viewed = self.viewed_point();
        let carried = (self.viewed_thresholds != Thresholds::default())
            .then(|| self.viewed_thresholds.clone());
        let node = &self.scene[index];
        let serial = node.history.current_version().serial;
        let mut next = (**node.history.current_bench()).clone();
        let mut puts: Vec<(u32, PutPoint)> = Vec::with_capacity(requests.len());
        let mut made: Vec<String> = Vec::new();
        let mut rebuilt: Vec<String> = Vec::new();
        let mut with_bars = String::new();
        for (number, label) in requests {
            let point = PointRef::new(recon, number as usize);
            if let Some(existing) = self.bench_item_from_point(point) {
                if let Some(asked) = label.filter(|asked| *asked != existing) {
                    return Err(format!(
                        "Point {number} is on the bench already as {existing}, so it cannot go \
                         on as {asked}; rename {existing} to call it {asked}."
                    ));
                }
                let track = self.rebuilt_with_patch_frame(point, &existing);
                let made_here = track.is_some();
                if let Some(track) = track {
                    next = install(&next, &existing, track)?;
                    rebuilt.push(format!(
                        "rebuilt {existing} from point {number}, which now carries a patch frame"
                    ));
                }
                puts.push((
                    number,
                    PutPoint {
                        label: existing,
                        made: made_here,
                    },
                ));
                continue;
            }
            let options = CreateTrackOptions {
                version: serial.as_u64(),
                label: Some(match label {
                    Some(label) => label.to_string(),
                    None => crate::scene::point_id(node, point.index()),
                }),
            };
            let (put, report) = bench::create_track(&next, node.edited(), number, &options)
                .map_err(|e| format!("Cannot put that point on the bench: {e}"))?;
            next = put;
            let mut text = format!("put point {number} on the bench as {}", report.label);
            if let Some(bars) = carried.as_ref().filter(|_| viewed == Some(point)) {
                let mut track = (**next.track(&report.label).expect("just put on")).clone();
                track.thresholds = bars.clone();
                let phrase = viewed::bars_phrase(bars);
                text.push_str(&format!(", with {phrase}"));
                with_bars = format!(", point {number} with {phrase}");
                next = install(&next, &report.label, track)?;
            }
            made.push(text);
            puts.push((
                number,
                PutPoint {
                    label: report.label,
                    made: true,
                },
            ));
        }
        let any_made = !made.is_empty();
        let mut phrases = Vec::new();
        match made.len() {
            0 => {}
            1 => phrases.append(&mut made),
            many => phrases.push(format!("put {many} points on the bench{with_bars}")),
        }
        match rebuilt.len() {
            0 => {}
            1 => phrases.append(&mut rebuilt),
            many => phrases.push(format!(
                "rebuilt {many} items from their points, which now carry a patch frame"
            )),
        }
        if !phrases.is_empty() {
            if let Some(why) = self.busy_refusal(recon) {
                return Err(why);
            }
            // Every phrase starts with a lower-case ASCII verb.
            let mut text = phrases.join(", and ");
            text[..1].make_ascii_uppercase();
            self.push_bench_step(index, next, text);
            if any_made {
                self.refresh_index_files(recon);
            }
        }
        Ok(points
            .iter()
            .map(|(point, _)| {
                puts.iter()
                    .find(|(named, _)| named == point)
                    .map(|(_, put)| put.clone())
                    .expect("every point named has a request")
            })
            .collect())
    }

    /// Why a step that edits `id`'s bench cannot run, or `None` when it can:
    /// the node busy, and then a view-only bench
    /// ([`Self::bench_view_only_refusal`]), whose sentence ends in what to do
    /// after the conversion for `step`.
    ///
    /// What every editing step asks first, and what greys the controls that
    /// offer one, so the greyed control and the refused call give one sentence.
    /// Putting a point on the bench, focusing, renaming, discarding and
    /// clearing are not edits of a track and ask only [`Self::busy_refusal`].
    pub(crate) fn bench_edit_refusal(&self, id: ReconId, step: ViewOnlyStep) -> Option<String> {
        self.busy_refusal(id)
            .or_else(|| self.bench_view_only_refusal(id, step))
    }

    /// Why `id`'s bench is view-only, or `None` when it is not.
    ///
    /// A `sift_files` reconstruction keeps its patches in the `.sift` files,
    /// so a point put on the bench from it carries no patch frame, and a
    /// track built there could not be committed back. Its bench items can be
    /// looked at, and nothing on its bench can be edited (`specs/gui/bench.md`
    /// § "A view-only bench"). The sentence ends in what to do after the
    /// conversion for `step` ([`view_only_sentence`]).
    pub(crate) fn bench_view_only_refusal(
        &self,
        id: ReconId,
        step: ViewOnlyStep,
    ) -> Option<String> {
        let node = self.node(id)?;
        node.edited()
            .has_feature_indexes()
            .then(|| view_only_sentence(&node.label, step))
    }

    /// Whether `id`'s bench is view-only ([`Self::bench_view_only_refusal`]).
    pub(crate) fn bench_is_view_only(&self, id: ReconId) -> bool {
        self.node(id)
            .is_some_and(|node| node.edited().has_feature_indexes())
    }

    /// The track a re-bench of `point` replaces the item `label` with, or
    /// `None` when the item stays as it is.
    ///
    /// An item put on the bench while the node was `sift_files` has no patch
    /// patch frame. Once the node carries embedded patches, putting the same
    /// point on the bench again builds the track afresh from the point's
    /// patch frame, under the item's own label, and keeps what the item itself
    /// holds ([`with_patch_frame_of`]). The bench is editable from the conversion
    /// on, so the item may have taken edits between the conversion and the
    /// re-bench, and none of them is dropped.
    fn rebuilt_with_patch_frame(&self, point: PointRef, label: &str) -> Option<EditableTrack> {
        if self.bench_is_view_only(point.recon) {
            return None;
        }
        let node = self.node(point.recon)?;
        let old = node.history.current_bench().track(label)?;
        if !lacks_patch_frame(old) {
            return None;
        }
        let options = CreateTrackOptions {
            version: node.history.current_version().serial.as_u64(),
            label: Some(label.to_string()),
        };
        let (fresh, report) =
            bench::create_track(&Bench::new(), node.edited(), point.point, &options).ok()?;
        let fresh = fresh.track(&report.label)?;
        matches!(&fresh.stage, Stage::Track(payload) if payload.patch_frame.is_some())
            .then(|| with_patch_frame_of(old, fresh))
    }

    /// Why the item `label` on `id`'s bench cannot be duplicated yet, or
    /// `None`: it is waiting for the patch frame a re-bench of its point
    /// would give it ([`Self::rebuilt_with_patch_frame`]).
    ///
    /// A copy drops the origin, so a copy made now would keep no patch frame and
    /// could never be given one. Cheap enough to grey Track View's *Duplicate*
    /// with every frame: it reads the point's stored patch frame rather than
    /// building a track.
    pub(crate) fn duplicate_refusal(&self, id: ReconId, label: &str) -> Option<String> {
        if self.bench_is_view_only(id) {
            return None;
        }
        let node = self.node(id)?;
        let track = node.history.current_bench().track(label)?;
        if !lacks_patch_frame(track) {
            return None;
        }
        let point = self.resolved_origin(node, track)?;
        node.edited().point(point)?.patch_frame()?;
        Some(format!(
            "{label} has no patch frame yet, and a copy of it would never get one. Put point \
             {point} on the bench again to give {label} the patch frame the point now carries, then \
             duplicate it."
        ))
    }

    /// The label of the item on `point`'s node's bench that came from
    /// `point`: its origin, followed to the cursor, is that point. `None` when
    /// no item did.
    pub(crate) fn bench_item_from_point(&self, point: PointRef) -> Option<String> {
        let node = self.node(point.recon)?;
        node.history
            .current_bench()
            .entries()
            .iter()
            .find(|entry| match &entry.item {
                BenchItem::Track(track) => self
                    .resolved_origin(node, track)
                    .is_some_and(|origin| origin == point.point),
                BenchItem::Measurement(_) => false,
            })
            .map(|entry| entry.label.clone())
    }

    /// Start a cluster-stage track on `image`'s node from `seed`, and focus
    /// it.
    ///
    /// The pixel is where the Image Detail panel's context menu was last
    /// opened, and a seed that names no shape takes the node's own default
    /// patch radius for that image, so a cluster starts at the scale the
    /// reconstruction already works at there.
    ///
    /// The label is `label` when the caller names one, and otherwise the one
    /// [`ClusterSeed::label`] mints from the image and the seed; either way a
    /// label another item holds takes core's `" (n)"` suffix.
    pub(crate) fn start_bench_cluster(
        &mut self,
        image: ImageRef,
        seed: &Seed,
        label: Option<&str>,
    ) -> Result<Seeded, String> {
        if let Some(why) = self.bench_edit_refusal(image.recon, ViewOnlyStep::NewCluster) {
            return Err(why);
        }
        let seeded = self.seeded_at(image, seed)?;
        let shape = match seeded.shape {
            Some(shape) => shape,
            None => ClusterSeed::shape_from_radius_px(f64::from(self.default_patch_radius(image))),
        };
        let index = self.node_index(image.recon)?;
        let node = &self.scene[index];
        let name = node
            .recon()
            .image_set
            .images
            .get(image.index())
            .map(|im| im.name.clone())
            .ok_or_else(|| "That image is no longer in the reconstruction.".to_string())?;
        let stem = crate::resect::basename(&name).rsplit_once('.').map_or_else(
            || crate::resect::basename(&name).to_string(),
            |(s, _)| s.to_string(),
        );
        let seed = ClusterSeed {
            image: image.image,
            image_stem: stem,
            pixel: seeded.pixel,
            shape,
            feature: seeded.feature,
            label: label.map(str::to_string),
        };
        let bench = Arc::clone(node.history.current_bench());
        let (next, report) = bench::create_cluster(&bench, &seed)
            .map_err(|e| format!("Cannot start a track there: {e}"))?;
        let text = format!(
            "Started {} on the bench{}",
            report.label,
            clamp_note(seeded.clamped_from, seeded.pixel)
        );
        self.push_bench_step(index, next, text);
        self.focus_put_item(image.recon, &report.label);
        // Putting something on the bench is the moment a search becomes
        // possible, so it is the moment to look for the index that would serve
        // one. The look is remembered, so the second item costs nothing.
        self.refresh_index_files(image.recon);
        Ok(Seeded {
            label: report.label,
            pixel: seeded.pixel,
            clamped_from: seeded.clamped_from,
        })
    }

    /// Add an observation of the track called `label` in `image`, at
    /// the place `seed` names.
    ///
    /// A seed with no shape of its own is added at the track's own scale, which
    /// is what the core step does with an [`ObservationSeed`] carrying none.
    pub(crate) fn add_bench_observation(
        &mut self,
        label: &str,
        image: ImageRef,
        seed: &Seed,
    ) -> Result<Seeded, String> {
        let seeded = self.seeded_at(image, seed)?;
        let (index, bench, track) = self.bench_step_target(image.recon, label)?;
        let name = self.image_name(image);
        let seed = ObservationSeed {
            image: image.image,
            pixel: seeded.pixel,
            shape: seeded.shape,
            provenance: match seeded.feature {
                Some(feature) => Provenance::Descriptor { feature },
                None => Provenance::Pixel,
            },
        };
        let (next, _report) = bench::add_observation(&track, &seed)
            .map_err(|e| format!("Cannot add that observation: {e}"))?;
        let bench = install(&bench, label, next)?;
        let text = format!(
            "Added {name} to {label}{}",
            clamp_note(seeded.clamped_from, seeded.pixel)
        );
        self.push_bench_step(index, bench, text);
        Ok(Seeded {
            label: label.to_string(),
            pixel: seeded.pixel,
            clamped_from: seeded.clamped_from,
        })
    }

    /// Set the verdict of one observation of the track called `label`, by hand.
    ///
    /// A verdict the observation already carries changes nothing, which the core
    /// step reports as `changed: false`; no version is pushed for it, because a
    /// history row that says nothing happened is a row that has to be undone for
    /// nothing. The row that says so is written instead
    /// (`no_effect`).
    pub(crate) fn set_bench_verdict(
        &mut self,
        id: ReconId,
        label: &str,
        observation: usize,
        verdict: Verdict,
    ) -> Result<(), String> {
        let (index, bench, track) = self.bench_step_target(id, label)?;
        let image = track
            .observations
            .get(observation)
            .map(|o| o.image as usize)
            .ok_or_else(|| format!("{label} has no observation {observation}."))?;
        let (next, report) = bench::set_verdict(&track, observation, verdict)
            .map_err(|e| format!("Cannot set that verdict: {e}"))?;
        let name = self.image_name(ImageRef::new(id, image));
        if !report.changed {
            self.no_effect(format!(
                "Left {name} {verdict} in {label}: no effect, it is {verdict} and pinned already"
            ));
            return Ok(());
        }
        let bench = install(&bench, label, next)?;
        let text = match (verdict, report.was == verdict) {
            (Verdict::In, false) => format!("Turned {name} in to {label}"),
            (Verdict::Out, false) => format!("Turned {name} out of {label}"),
            (_, true) => format!("Pinned {name} ({verdict}) in {label}"),
        };
        self.push_bench_step(index, bench, text);
        Ok(())
    }

    /// Hand the verdicts of `observations` back to the thresholds: clear the
    /// pins a hand verdict set, and let the bars decide the rows together
    /// (`sfmtool_core::bench::unpin_verdicts`).
    ///
    /// One version for all of them, as a hand verdict is one; a call none of
    /// whose rows is pinned is a no-effect row instead. The log names the image
    /// when one row is named, and counts the rows otherwise.
    pub(crate) fn unpin_bench_verdicts(
        &mut self,
        id: ReconId,
        label: &str,
        observations: &[usize],
    ) -> Result<(), String> {
        let (index, bench, track) = self.bench_step_target(id, label)?;
        if let Some(&missing) = observations
            .iter()
            .find(|&&i| i >= track.observations.len())
        {
            return Err(format!("{label} has no observation {missing}."));
        }
        let (next, report) = bench::unpin_verdicts(&track, observations)
            .map_err(|e| format!("Cannot unpin those verdicts: {e}"))?;
        let one = match observations {
            [observation] => Some((
                *observation,
                self.image_name(ImageRef::new(
                    id,
                    track.observations[*observation].image as usize,
                )),
            )),
            _ => None,
        };
        if !report.changed {
            self.no_effect(match &one {
                Some((_, name)) => {
                    format!("Left {name} to the thresholds in {label}: no effect, it is not pinned")
                }
                None => format!(
                    "Left the verdicts to the thresholds in {label}: no effect, none of them is \
                     pinned"
                ),
            });
            return Ok(());
        }
        // Where the unpin handed the reference to the rule's pick on another
        // row, the scores were read against the outgoing bitmap, so the bars
        // judged nothing: the evaluation that follows renders the new one,
        // judges the rows and logs what it moved.
        // The row named is the one the render will take (core's
        // `bitmap_target`), which is the rule's pick unless no reading has
        // given the rule a pick yet (the render runs the rule).
        // Where fewer than two `in` rows carry a keypoint the render makes a
        // bitmap for judging instead, from every row with one.
        let keyed_ins = next
            .observations
            .iter()
            .filter(|o| {
                o.verdict == Verdict::In && o.track.as_ref().is_some_and(|m| m.keypoint.is_some())
            })
            .count();
        let pending = report.bitmap_pending.then(|| {
            if keyed_ins < 2 {
                return "waiting for a bitmap for judging to be rendered from the rows with a \
                        keypoint, in or out"
                    .to_string();
            }
            let from = sfmtool_core::bench::bitmap_target(&next)
                .flatten()
                .map(|row| {
                    self.image_name(ImageRef::new(id, next.observations[row].image as usize))
                })
                .unwrap_or_else(|| "the rule's pick at the render".to_string());
            format!("waiting for the bitmap to be rendered from {from}")
        });
        let text = match &one {
            Some((_, name)) if pending.is_some() => format!(
                "Handed {name} back to the thresholds in {label}: {}",
                pending.as_deref().unwrap_or_default()
            ),
            Some((observation, name)) => format!(
                "Handed {name} back to the thresholds in {label}: {}",
                next.observations[*observation].verdict
            ),
            None => {
                // What moved, and then the track's totals, each said as what
                // it is: a bare "0 in, 4 out" after a hand-back of every row
                // reads as the totals while counting only the changes.
                let moved = match (report.turned_in, report.turned_out) {
                    (0, 0) => "none moved".to_string(),
                    (n, 0) => format!("{n} turned in"),
                    (0, n) => format!("{n} turned out"),
                    (i, o) => format!("{i} turned in and {o} turned out"),
                };
                let total_in = next
                    .observations
                    .iter()
                    .filter(|o| o.verdict == Verdict::In)
                    .count();
                format!(
                    "Handed {} {} back to the thresholds in {label}: {moved}, leaving {} in, \
                     {} out",
                    report.unpinned,
                    if report.unpinned == 1 {
                        "verdict"
                    } else {
                        "verdicts"
                    },
                    total_in,
                    next.observations.len() - total_in
                )
            }
        };
        let text = match (&one, &pending) {
            (None, Some(pending)) => format!("{text}; {pending}"),
            _ => text,
        };
        let bench = install(&bench, label, next)?;
        self.push_bench_step(index, bench, text);
        Ok(())
    }

    /// Pin the verdicts of `observations` as they stand
    /// (`sfmtool_core::bench::pin_verdicts`): no verdict moves, and the bars
    /// leave the rows alone from then on.
    ///
    /// One version for all of them, as an unpin is one; a call all of whose
    /// rows are pinned already is a no-effect row instead. The log names the
    /// image when one row is named, and otherwise counts the rows it pinned
    /// and how many of those are `in` and `out`.
    pub(crate) fn pin_bench_verdicts(
        &mut self,
        id: ReconId,
        label: &str,
        observations: &[usize],
    ) -> Result<(), String> {
        let (index, bench, track) = self.bench_step_target(id, label)?;
        if let Some(&missing) = observations
            .iter()
            .find(|&&i| i >= track.observations.len())
        {
            return Err(format!("{label} has no observation {missing}."));
        }
        let (next, report) = bench::pin_verdicts(&track, observations)
            .map_err(|e| format!("Cannot pin those verdicts: {e}"))?;
        let one = match observations {
            [observation] => Some((
                *observation,
                self.image_name(ImageRef::new(
                    id,
                    track.observations[*observation].image as usize,
                )),
            )),
            _ => None,
        };
        if !report.changed {
            self.no_effect(match &one {
                Some((_, name)) => {
                    format!("Left {name} pinned in {label}: no effect, it is pinned already")
                }
                None => format!(
                    "Left the verdicts pinned in {label}: no effect, every one of them is \
                     pinned already"
                ),
            });
            return Ok(());
        }
        let text = match &one {
            Some((observation, name)) => format!(
                "Pinned {name} ({}) in {label}",
                next.observations[*observation].verdict
            ),
            None => {
                // The rows this step pinned: pinned now and not before.
                let kept = track
                    .observations
                    .iter()
                    .zip(&next.observations)
                    .filter(|(was, is)| !was.pinned && is.pinned && is.verdict == Verdict::In)
                    .count();
                format!(
                    "Pinned {} {} in {label}: {kept} in, {} out",
                    report.pinned,
                    if report.pinned == 1 {
                        "verdict"
                    } else {
                        "verdicts"
                    },
                    report.pinned - kept
                )
            }
        };
        let bench = install(&bench, label, next)?;
        self.push_bench_step(index, bench, text);
        Ok(())
    }

    /// Apply one hand edit of a track's geometry: a sighting placed, the
    /// patch resized or turned, or one cluster-stage sighting's shape set.
    ///
    /// The one call behind every handle of the Image Detail panel's bench layer
    /// and behind the wire's eight patch tools, so a drag and a tool call are
    /// the same version carrying the same sentence
    /// (`specs/gui/multi-panel-image-browser.md` § "The bench layer"). One version per
    /// gesture: a drag pushes nothing until it is released, and a release that
    /// changed nothing -- the sighting put back where it was, the outline the
    /// size it already had -- pushes nothing at all.
    ///
    /// A size is reported in the pixels of the sighting the gesture named,
    /// because a world half-length says nothing to someone looking at a
    /// photograph; the world number is the fallback for a patch that does not
    /// project into that sighting's image.
    pub(crate) fn edit_bench_patch(
        &mut self,
        id: ReconId,
        label: &str,
        edit: &PatchEdit,
    ) -> Result<PatchEdited, String> {
        let (index, bench, track) = self.bench_step_target(id, label)?;
        let (next, report) = geometry::apply(&track, self.scene[index].edited(), edit)
            .map_err(|e| format!("Cannot edit that patch: {e}"))?;
        let edited = PatchEdited {
            changed: report.changed(),
            pixel: report.pixel(),
            clamped_from: report.clamped_from(),
        };
        if !edited.changed {
            let landed = edited.pixel.unwrap_or_default();
            self.no_effect(format!(
                "{}{}",
                report.no_effect_sentence(label),
                clamp_note(edited.clamped_from, landed)
            ));
            return Ok(edited);
        }
        let text = self.patch_edit_label(id, label, &next, &report);
        let bench = install(&bench, label, next)?;
        self.push_bench_step(index, bench, text);
        Ok(edited)
    }

    /// The version label one patch edit takes: what moved, by how much, and in
    /// whose pixels.
    fn patch_edit_label(
        &self,
        id: ReconId,
        label: &str,
        next: &EditableTrack,
        report: &geometry::EditReport,
    ) -> String {
        match report {
            geometry::EditReport::TranslatedToPixel(report) => {
                let centre = report.center;
                format!(
                    "Moved {label} by {:.3} units to ({:.3}, {:.3}, {:.3}){}",
                    Readable(report.moved),
                    Readable(centre.x),
                    Readable(centre.y),
                    Readable(centre.z),
                    clamp_note(report.clamped_from, report.pixel)
                )
            }
            // One step moves the patch in two directions, and the sentence says
            // which: a displacement along the normal is a statement about depth
            // whose **sign** is half the answer -- a patch pushed away from the
            // cameras and one pulled toward them say opposite things -- while a
            // tangential one has nothing but its length to report. A mixed
            // displacement names both parts, which is the only reading that
            // works for either.
            geometry::EditReport::Translated(report) => {
                let centre = report.center;
                let by = report.by;
                let across = by.x.hypot(by.y);
                let how = if across == 0.0 && by.z != 0.0 {
                    format!("{:.3} units along its normal", Readable(by.z))
                } else if by.z == 0.0 {
                    format!("{:.3} units", Readable(report.moved))
                } else {
                    format!(
                        "{:.3} units across its plane and {:.3} along its normal",
                        Readable(across),
                        Readable(by.z)
                    )
                };
                format!(
                    "Moved {label} by {how} to ({:.3}, {:.3}, {:.3})",
                    Readable(centre.x),
                    Readable(centre.y),
                    Readable(centre.z)
                )
            }
            // The turn actually made, and the observation that cut it short
            // where one did: a tilt held against the cap has to say why it went
            // no further, the way a slide says a pixel was brought inside the
            // photograph. The bar is core's own constant, so the rule and the
            // sentence about it cannot drift apart.
            geometry::EditReport::Tilted(report) => {
                let stopped = report
                    .stopped
                    .map(|stop| {
                        format!(
                            ", stopped {:.1} degrees from {}",
                            sfmtool_core::bench::MAX_TILT_DEG,
                            self.image_name(ImageRef::new(id, stop.image as usize))
                        )
                    })
                    .unwrap_or_default();
                format!("Tilted {label} by {:.1} degrees{stopped}", report.degrees)
            }
            geometry::EditReport::Sighted(report) => {
                let name = self.image_name(ImageRef::new(id, report.image as usize));
                let moved = report
                    .moved_px
                    .map(|px| format!(" ({px:.1} px)"))
                    .unwrap_or_default();
                format!(
                    "Moved observation {} of {label} to ({:.1}, {:.1}) in {name}{moved}{}",
                    report.observation,
                    report.pixel[0],
                    report.pixel[1],
                    clamp_note(report.clamped_from, report.pixel)
                )
            }
            geometry::EditReport::Resized(report) => {
                let size = self.patch_size_phrase(id, next, report.observation);
                let note = clamp_note(report.clamped_from, report.pixel.unwrap_or_default());
                format!("Resized {label} to {size}{note}")
            }
            geometry::EditReport::Spun(report) => {
                format!("Spun {label} by {:.1} degrees", report.degrees)
            }
            geometry::EditReport::SpunShape { report, degrees } => format!(
                "Spun observation {} of {label} by {degrees:.1} degrees",
                report.observation
            ),
            geometry::EditReport::Shaped(report) => {
                let name = self.image_name(ImageRef::new(id, report.image as usize));
                format!(
                    "Shaped observation {} of {label} to {:.1} px in {name}",
                    report.observation, report.half_px
                )
            }
        }
    }

    /// How large the patch now is, as the phrase the resize sentence ends on.
    ///
    /// In the pixels of the sighting the resize was named at, because a world
    /// half-length says nothing to someone looking at a photograph; in world
    /// units only when the gesture named no sighting or the patch does not
    /// project into its image. A resize in the **3D viewer** names none: the
    /// square dragged there is the patch itself, in the world, so the world
    /// half-length is the honest number and no photograph is picked to stand
    /// in for it. `at` is an **observation** index, not an image:
    /// the size a person reads off an outline is the size of the outline drawn
    /// at that sighting, which is the patch slid onto the sighting's
    /// keypoint's ray ([`geometry::SeenSquare`]).
    fn patch_size_phrase(&self, id: ReconId, track: &EditableTrack, at: Option<usize>) -> String {
        let px = at.and_then(|index| {
            let observation = track.observations.get(index)?;
            let image = observation.image as usize;
            let node = self.node(id)?;
            let (camera, pose) = geometry::view_of(&node.edited().base.image_set, image)?;
            let half = match track.stage_kind() {
                StageKind::Track => {
                    let patch_frame = track.track()?.patch_frame.as_ref()?;
                    let square = geometry::SeenSquare::of_observation(
                        patch_frame,
                        &camera,
                        &pose,
                        observation,
                    );
                    geometry::half_width_px(&square.patch, &camera, &pose)?
                }
                StageKind::Cluster => sfmtool_core::bench::half_width_px(
                    observation.shape()?,
                    track.cluster()?.radius,
                ),
            };
            Some(format!(
                "{half:.1} px in {}",
                self.image_name(ImageRef::new(id, image))
            ))
        });
        px.unwrap_or_else(|| {
            track
                .track()
                .and_then(|payload| payload.patch_frame.as_ref())
                .map(|patch_frame| format!("a half-length of {:.4}", patch_frame.half_extent[0]))
                .unwrap_or_else(|| "its new size".to_string())
        })
    }

    /// Set the track's bars to `thresholds` and paint the proposed verdicts
    /// onto its unpinned observations.
    ///
    /// One version for the two, because they are one gesture: a threshold
    /// box's release in Track View, or one `apply_bench_track_thresholds`
    /// call, and what it applies is the painting those bars produce.
    pub(crate) fn apply_bench_thresholds(
        &mut self,
        id: ReconId,
        label: &str,
        thresholds: &Thresholds,
    ) -> Result<(), String> {
        let (index, bench, track) = self.bench_step_target(id, label)?;
        let mut with_bars = (*track).clone();
        with_bars.thresholds = thresholds.clone();
        let (next, report) = bench::apply_thresholds(&with_bars);
        // The bars are half of what this step is: moving one and painting nothing
        // is still a change, and leaving both where they are and painting nothing
        // is not.
        if !report.changed && with_bars.thresholds == track.thresholds {
            self.no_effect(format!(
                "Applied the thresholds to {label}: no effect, every verdict is already the \
                 one they propose"
            ));
            return Ok(());
        }
        let bench = install(&bench, label, next)?;
        let text = format!(
            "Applied the thresholds to {label}: {} in, {} out, {} pinned, {} unmeasured",
            report.turned_in, report.turned_out, report.pinned, report.unmeasured
        );
        self.push_bench_step(index, bench, text);
        Ok(())
    }

    /// Make `observation` the track's reference, the row its patch bitmap is
    /// rendered from, and pin it (`sfmtool_core::bench::set_reference`): Track
    /// View's *Set as reference* and the wire's `set_bench_track_reference`.
    ///
    /// One version. The step drops the bitmap unless the row held the
    /// reference already, and the live evaluation that follows every step
    /// renders it from the row and scores every row against it. A call on the
    /// reference the track holds on a pinned row is a no-effect row instead.
    pub(crate) fn set_bench_reference(
        &mut self,
        id: ReconId,
        label: &str,
        observation: usize,
    ) -> Result<(), String> {
        let (index, bench, track) = self.bench_step_target(id, label)?;
        let (next, report) = bench::set_reference(&track, observation)
            .map_err(|e| format!("Cannot set that reference: {e}"))?;
        let name = self.image_name(ImageRef::new(
            id,
            track.observations[observation].image as usize,
        ));
        if !report.changed {
            self.no_effect(format!(
                "Set {name} as the reference of {label}: no effect, it is the reference already"
            ));
            return Ok(());
        }
        let text = match report.was {
            Some(was) if was != observation => {
                let before = track
                    .observations
                    .get(was)
                    .map(|o| self.image_name(ImageRef::new(id, o.image as usize)))
                    .unwrap_or_else(|| format!("observation {was}"));
                format!("Set {name} as the reference of {label}, in place of {before}")
            }
            Some(_) => format!("Set {name} as the reference of {label}, and pinned it"),
            None => format!("Set {name} as the reference of {label}"),
        };
        let bench = install(&bench, label, next)?;
        self.push_bench_step(index, bench, text);
        Ok(())
    }

    /// Accept the walk the last fit refused for one sighting: put it at the
    /// pixel the fit's kernels would have taken it to
    /// ([`sfmtool_core::bench::TrackMeasurement::walked_to`]).
    ///
    /// The core step is `sight_observation`, so the sighting is pinned and the
    /// measurements read at the seed are dropped exactly as they are for a
    /// sighting placed by hand; the wire does the same by calling
    /// `sight_bench_observation` with that pixel. One version, labelled as the
    /// acceptance it is.
    pub(crate) fn accept_bench_walk(
        &mut self,
        id: ReconId,
        label: &str,
        observation: usize,
    ) -> Result<(), String> {
        let (index, bench, track) = self.bench_step_target(id, label)?;
        let row = track
            .observations
            .get(observation)
            .ok_or_else(|| format!("{label} has no observation {observation}."))?;
        let walked = row
            .track
            .as_ref()
            .filter(|_| track.stage_kind() == StageKind::Track);
        let Some((to, px)) = walked.and_then(|m| Some((m.walked_to?, m.walked_px))) else {
            return Err(format!(
                "Cannot accept a walk for observation {observation} of {label}: the last \
                 fit did not keep it at its seed."
            ));
        };
        let (next, report) =
            bench::sight_observation(&track, self.scene[index].edited(), observation, to)
                .map_err(|e| format!("Cannot accept that walk: {e}"))?;
        let name = self.image_name(ImageRef::new(id, row.image as usize));
        if !report.changed {
            self.no_effect(format!(
                "Accepted the walk of observation {observation} of {label}: no effect, it \
                 already sits there"
            ));
            return Ok(());
        }
        let bench = install(&bench, label, next)?;
        let text = format!(
            "Accepted the walk of observation {observation} of {label}: moved {:.1} px to \
             ({:.1}, {:.1}) in {name}{}",
            report.moved_px.or(px).unwrap_or(f64::NAN),
            report.pixel[0],
            report.pixel[1],
            clamp_note(report.clamped_from, report.pixel)
        );
        self.push_bench_step(index, bench, text);
        Ok(())
    }

    /// Put a copy of the track called `label` on the bench beside it, and
    /// report the label the copy took.
    ///
    /// What a second patch over neighbouring ground is started from: the copy
    /// carries the geometry and the judgements and drops only the origin, so a
    /// commit of it creates a point rather than replacing the one the original
    /// came from ([`sfmtool_core::bench::duplicate`]). The copy is the focused
    /// item when the step returns, because it is the thing about to be moved.
    pub(crate) fn duplicate_bench_item(
        &mut self,
        id: ReconId,
        label: &str,
    ) -> Result<String, String> {
        if let Some(why) = self
            .bench_edit_refusal(id, ViewOnlyStep::Track)
            .or_else(|| self.duplicate_refusal(id, label))
        {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let bench = Arc::clone(self.scene[index].history.current_bench());
        let (next, report) = bench::duplicate(&bench, label)
            .map_err(|e| format!("Cannot duplicate that item: {e}"))?;
        let text = format!("Duplicated {label} as {}", report.label);
        self.push_bench_step(index, next, text);
        self.focus_put_item(id, &report.label);
        Ok(report.label)
    }

    /// Move the named observations off the track called `label` onto a second
    /// track beside it, focus that one, and report the label it took.
    pub(crate) fn split_bench_track(
        &mut self,
        id: ReconId,
        label: &str,
        observations: &[usize],
    ) -> Result<String, String> {
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::Track) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let node = &self.scene[index];
        let bench = Arc::clone(node.history.current_bench());
        let (next, report) = bench::split(&bench, node.edited(), label, observations)
            .map_err(|e| format!("Cannot split that track: {e}"))?;
        let text = format!(
            "Split {} observations off {label} as {}",
            report.moved, report.label
        );
        // The observations left behind are renumbered, so the selected indexes
        // would name other observations of this track.
        self.clear_bench_rows(id);
        self.push_bench_step(index, next, text);
        self.focus_put_item(id, &report.label);
        Ok(report.label)
    }

    /// What Track View's *Edit* box asks of `id`'s bench.
    ///
    /// Ticked (`true`), the selected point is put on the bench and focused, or
    /// the item already there is focused when one came from that point
    /// ([`Self::put_point_on_bench`]). The first is a bench step and the
    /// second is not. With no point selected on `id`, or a selected point the
    /// version at the cursor no longer holds
    /// ([`Self::selected_point_held_in`]), the tick focuses the
    /// most recently focused item still on a bench ([`Self::most_recent_item_of`]),
    /// which may be on another node and selects it, and is refused with the
    /// ways in when there is none. Cleared (`false`), nothing is focused and
    /// every item stays on the bench ([`Self::unfocus_bench_item`]), which is
    /// no step.
    pub(crate) fn set_editing(&mut self, id: ReconId, on: bool) -> Result<(), String> {
        if !on {
            self.unfocus_bench_item();
            return Ok(());
        }
        match self.selected_point_held_in(id) {
            Some(index) => self
                .put_point_on_bench(PointRef::new(id, index), None)
                .map(|_| ()),
            None => {
                let (node, label) = self
                    .most_recent_item_of(sfmtool_core::bench::ItemKind::Track)
                    .ok_or_else(crate::track_view::nothing_to_edit)?;
                self.focus_bench_item(node, &label)
            }
        }
    }

    /// The selected point's local index on `id` when the version at `id`'s
    /// cursor holds that point, and `None` otherwise.
    ///
    /// A selection the version no longer holds (a deleted point, or an index
    /// past the end of the points) is no selection to Track View: its *Edit*
    /// box and [`Self::set_editing`] both read the selection through this, so
    /// a tick the box offers as a return to the most recent item does that,
    /// rather than trying to put a missing point on the bench.
    pub(crate) fn selected_point_held_in(&self, id: ReconId) -> Option<usize> {
        let index = self.selected_point_in(id)?;
        let node = crate::scene::node_by_id(&self.scene, id)?;
        node.edited().point(index as u32).is_some().then_some(index)
    }

    /// *Start cluster on the bench here*, chosen in the Image Detail panel at
    /// `pixel` of `image`: a cluster-stage track put on the bench there and
    /// focused, and Track View raised on it.
    ///
    /// The cluster starts at the size the reconstruction's own patches project
    /// to in this image, so it starts at the scale the node already works at
    /// there. Applied by `app.rs` once the dock is back in the state, since the
    /// raise is a layout operation; a refusal is one failed row and no raise.
    /// Track View is not raised over Image Detail when the two share a node
    /// ([`Self::show_panel_beside`]).
    pub(crate) fn start_cluster_here(&mut self, image: ImageRef, pixel: [f32; 2]) {
        let radius = self.default_patch_radius(image);
        let seed = Seed::Pixel {
            pixel: [f64::from(pixel[0]), f64::from(pixel[1])],
            radius_px: Some(f64::from(radius)),
        };
        match self.start_bench_cluster(image, &seed, None) {
            Ok(_) => {
                self.show_panel_beside(crate::dock::Tab::TrackView, crate::dock::Tab::ImageDetail)
            }
            Err(why) => self.action_log.fail(Kind::Bench, why),
        }
    }

    /// Focus the item at `position` on `id`'s bench, which selects the node it
    /// is on, and raise the panel that edits it on it, Track View for a track
    /// and Measurement View for a measurement: a Scene tree double-click on a
    /// Bench row.
    ///
    /// An item already focused writes no row: the gesture asked for the panel,
    /// and the panel is what it gets. Applied by `app.rs` once the dock is
    /// back in the state, since the raise is a layout operation.
    pub(crate) fn edit_bench_item_at(&mut self, id: ReconId, position: usize) {
        let Some(label) = self.bench_label_at(id, position) else {
            return;
        };
        if self.focused_item_label(id) != Some(label.as_str()) {
            if let Err(why) = self.focus_bench_item(id, &label) {
                self.action_log.fail(Kind::Selection, why);
                return;
            }
        }
        // Beside the Scene tree, never over it (G2, G9).
        let tab = match self.focused_item_kind() {
            Some(sfmtool_core::bench::ItemKind::Measurement) => crate::dock::Tab::MeasurementView,
            _ => crate::dock::Tab::TrackView,
        };
        self.show_panel_beside(tab, crate::dock::Tab::SceneGraph);
    }

    /// A click on the Scene tree's Bench row of the item at `position` on
    /// `id`'s bench (G1): a click selects the node and does nothing to the
    /// bench. A Ctrl-click on the focused item's row unfocuses it, as
    /// clearing *Edit* does ([`Self::unfocus_bench_item`]), since the focused
    /// item is the row drawn selected; on any other row it is a click.
    pub(crate) fn click_bench_item(&mut self, id: ReconId, position: usize, click: Click) {
        let focused = self
            .bench_label_at(id, position)
            .is_some_and(|label| self.focused_item_label(id) == Some(label.as_str()));
        if click.toggles() && focused {
            self.unfocus_bench_item();
        } else {
            self.select_recon(id);
        }
    }

    /// The label of the item at `position` on `id`'s whole bench, as a Bench
    /// row names it.
    fn bench_label_at(&self, id: ReconId, position: usize) -> Option<String> {
        self.bench(id)
            .and_then(|bench| bench.entries().get(position))
            .map(|entry| entry.label.clone())
    }

    /// Take the item called `label` off the bench.
    ///
    /// No confirmation anywhere that calls this: a discard is a version, and an
    /// undo puts the item back where it was. Discarding the focused item
    /// unfocuses it, so Track View leaves Edited mode rather than switching
    /// to an item nobody asked for; the undo does not focus it again. The
    /// selection is then what clearing *Edit* leaves: the item's origin when
    /// it resolved before the discard, and otherwise no point.
    pub(crate) fn discard_bench_item(&mut self, id: ReconId, label: &str) -> Result<(), String> {
        if let Some(why) = self.busy_refusal(id) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let bench = Arc::clone(self.scene[index].history.current_bench());
        let next = bench
            .discard(label)
            .map_err(|e| format!("Cannot discard that item: {e}"))?;
        let text = format!("Discarded {label} from the bench");
        let left = self.left_origin_on(id);
        self.push_bench_step(index, next, text);
        self.select_after_discard(left);
        Ok(())
    }

    /// [`Self::left_origin`] when the focused item is on `id`'s bench, and
    /// `None` otherwise.
    fn left_origin_on(&self, id: ReconId) -> Option<Option<PointRef>> {
        if self.focused_item.is_some_and(|focused| focused.node == id) {
            self.left_origin()
        } else {
            None
        }
    }

    /// The selection after a step that may have taken the focused item off
    /// the bench. `left` is `Some` when the item was on that bench, holding
    /// its origin as it resolved before the step; when the step unfocused
    /// the item, that origin is selected, or the point selection cleared.
    fn select_after_discard(&mut self, left: Option<Option<PointRef>>) {
        if let (Some(origin), None) = (left, self.focused_item) {
            self.select_left_origin(origin);
        }
    }

    /// Take every item off the bench, the points and the clusters alike.
    ///
    /// The two Scene tree groups are one bench, so *Clear the Bench* on either
    /// clears both. Like a discard it is one version and asks for no
    /// confirmation: an undo puts every item back. The focused item, when it
    /// was on this bench, is unfocused, and the selection is left as a discard
    /// of it leaves it. Clearing an empty bench is no step.
    pub(crate) fn clear_bench(&mut self, id: ReconId) -> Result<(), String> {
        if let Some(why) = self.busy_refusal(id) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let bench = Arc::clone(self.scene[index].history.current_bench());
        if bench.is_empty() {
            self.no_effect("Cleared the bench: no effect, nothing is on it".to_string());
            return Ok(());
        }
        let count = bench.len();
        let items = if count == 1 { "item" } else { "items" };
        let text = format!("Cleared the bench of {count} {items}");
        let left = self.left_origin_on(id);
        self.push_bench_step(index, Bench::new(), text);
        self.select_after_discard(left);
        Ok(())
    }

    /// Rename the item called `label` to `to`.
    pub(crate) fn rename_bench_item(
        &mut self,
        id: ReconId,
        label: &str,
        to: &str,
    ) -> Result<(), String> {
        if let Some(why) = self.busy_refusal(id) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let bench = Arc::clone(self.scene[index].history.current_bench());
        if bench.position(label).is_none() {
            return Err(format!("Nothing on the bench is called {label}."));
        }
        // A rename to the label an item already holds is no step: core allows it,
        // and a version for it would have to be undone for nothing.
        if label == to {
            self.no_effect(format!(
                "Renamed {label} on the bench: no effect, it is called {to} already"
            ));
            return Ok(());
        }
        let next = bench
            .rename(label, to)
            .map_err(|e| format!("Cannot rename that item: {e}"))?;
        // The item keeps its ID, so the focused item and the selected
        // observations follow it to the new label.
        let text = format!("Renamed {label} to {to} on the bench");
        self.push_bench_step(index, next, text);
        Ok(())
    }

    /// Write the track called `label` into the node's reconstruction.
    ///
    /// The one bench step that changes both halves of the version, and the one
    /// whose row is an `Edit`: the map the core commit reports is pushed as it
    /// stands, so an index taken before the commit is followed across it like
    /// any other point edit's, and an undo restores the pair -- the point gone,
    /// and the track back to the half it had before.
    ///
    /// The track's origin is **followed to the cursor** first. It names the
    /// point by the index it held in the version the track was put on the bench
    /// from, and any number of edits may have moved it since; the version
    /// graph's own walk is what says where it is now, and an origin that names
    /// nothing leaves the commit creating a point rather than replacing one.
    ///
    /// What comes back is the point it wrote ([`Committed`]), because the whole
    /// of what a commit produces is one row of the reconstruction and a caller
    /// that cannot name it has to go looking for it. The wire reports its index
    /// and its id.
    ///
    /// **The written point becomes the selection**, through
    /// [`AppState::select_point`] like any other, so the viewport puts the
    /// track rays on it and Track View opens on it --
    /// wherever the selection happened to be, and whether the commit replaced a
    /// point or created one. A commit is a gesture about one point, and the
    /// index it landed at is the one thing the person who asked for it cannot
    /// work out. That replaces the map-following every other edit does here:
    /// the map carries a selection that was already on the origin to the same
    /// row this puts it on, and says nothing about one that was elsewhere.
    /// The track is re-seated on the written point before the selection moves,
    /// so the written point is its origin and a focused track stays focused,
    /// including one that had no origin before the commit.
    ///
    /// **A commit onto a point that already holds exactly this track pushes no
    /// version**, and says so in the no-effect row every bench step answers a
    /// nothing-to-do with. Pressing *Commit* twice over would otherwise delete
    /// the point and re-add an identical one at a new index for each press. The
    /// point is still selected, because the gesture is a question about where
    /// it is as much as an instruction.
    pub(crate) fn commit_bench_track(
        &mut self,
        id: ReconId,
        label: &str,
    ) -> Result<Committed, String> {
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::Track) {
            return Err(why);
        }
        // The one bench step that writes the reconstruction, so a camera
        // model proposal open on the node refuses it, as it refuses the node's
        // other edits; an MCP commit has applied the proposal by now.
        if let Some(why) = self.proposal_refusal(id) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let node = &self.scene[index];
        let bench = Arc::clone(node.history.current_bench());
        let track = bench
            .track(label)
            .ok_or_else(|| self.no_such_track(id, label))?;
        let serial = node.history.current_version().serial;
        let seated = match self.resolved_origin(node, track) {
            Some(point) => track.with_origin(serial.as_u64(), point),
            None => {
                let mut without = (**track).clone();
                without.origin = None;
                without
            }
        };
        let node_label = node.label.clone();

        let (next, report) = bench::commit(node.edited(), &seated)
            .map_err(|e| format!("Cannot commit {label}: {e}"))?;
        // A commit onto a point that already holds exactly this track writes
        // nothing: no version, and the bench left as it stands -- the track is
        // seated on that point already, which is how the commit came to have
        // nothing to do. The point is selected all the same, because a person
        // who pressed Commit is asking where it went.
        if !report.changed {
            self.no_effect(format!(
                "Committed {label}: no effect, point {} already holds this track",
                report.point
            ));
            self.select_point(PointRef::new(id, report.point as usize));
            return Ok(Committed {
                point: report.point,
                replaced: None,
                changed: false,
            });
        }
        // The track stays on the bench, seated on the point it just wrote, so
        // a second commit replaces that rather than putting a second point on
        // one surface. It is seated at the version the commit was computed
        // *from*, by the index the point held there -- the one it replaced, or,
        // for a creation, the index it took, which that version's map carries
        // forward unchanged. The walk from there is what says where the point
        // is at whatever version the cursor later rests on.
        let settled = seated.with_origin(serial.as_u64(), report.replaced.unwrap_or(report.point));
        let bench = install(&bench, label, settled)?;
        let text = report.label(&node_label);
        let created = created_points(&next, &report);
        let node = &mut self.scene[index];
        let serial = node.history.push_pair(
            Some(next),
            Arc::new(bench),
            None,
            report.map.clone(),
            text.clone(),
            created,
        );
        let parent = version_before(node, serial);
        self.action_log
            .record(Kind::Edit, version_step_text(&text, parent, serial));
        self.settle_focused_item(id);
        // After the row the edit wrote, because that is the order the two
        // happened in: the point the selection moves to is a row of the version
        // the line above just announced.
        self.select_point(PointRef::new(id, report.point as usize));
        Ok(Committed {
            point: report.point,
            replaced: report.replaced,
            changed: true,
        })
    }

    /// Fit the track called `label` at the stage it is in, on a worker thread.
    ///
    /// The step that **moves** the track: at the track stage it localizes every
    /// sighting against the patch, re-triangulates the `in` ones, re-centres
    /// the patch frame and renders the stored bitmap from the reference view, and
    /// then reads the result back so the numbers it leaves behind are the ones
    /// an evaluation reports. The reading looks for each peak within the
    /// track's own `max_shift_px`.
    ///
    /// The photographs the kernels read are decoded **on that worker**: the
    /// file reads and the pyramid builds are seconds of work, and a step that
    /// did them here would hold the frame -- and the wire's reply window --
    /// for the whole of it before the task it defers to had begun. What
    /// crosses to the worker is [`crate::state::edits::ViewSources`] -- the
    /// path of each photograph and a handle on the viewer's photograph cache,
    /// which hands back what it holds and decodes the rest in parallel -- with
    /// a clone of the value at the cursor and a clone of the track, so the
    /// worker holds no reference into the scene.
    ///
    /// **What the track alone decides is decided here**, through
    /// [`sfmtool_core::bench::fit_preconditions`], which carries the two-`in`
    /// rule a reading does not have. So a track that cannot be fitted is
    /// refused in the caller's own hand -- a greyed button, a status line, a
    /// tool error -- rather than starting a task whose only act is to decode a
    /// dozen images and then fail.
    pub(crate) fn start_bench_fit(
        &mut self,
        id: ReconId,
        label: &str,
    ) -> Result<Option<u64>, String> {
        self.start_bench_fit_at(id, label, None)
    }

    /// [`Self::start_bench_fit`], classifying at the per-axis pixel noise
    /// `sigma_px` rather than the reconstruction's measured one when it is
    /// given. A reconstruction holding no finite point measures none, so this
    /// is how a fit over it is asked for.
    pub(crate) fn start_bench_fit_at(
        &mut self,
        id: ReconId,
        label: &str,
        sigma_px: Option<f64>,
    ) -> Result<Option<u64>, String> {
        let lead = format!("Cannot fit {label}: ");
        let outcome = self
            .begin_bench_fit(id, label, sigma_px)
            .map_err(|why| led(&lead, &lead, why));
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Bench, message.clone());
        }
        outcome
    }

    /// The fit up to the moment the worker has it, so that everything this can
    /// refuse is refused before a photograph is read.
    fn begin_bench_fit(
        &mut self,
        id: ReconId,
        label: &str,
        sigma_px: Option<f64>,
    ) -> Result<Option<u64>, String> {
        let (_, _, track) = self.bench_step_target(id, label)?;
        bench::fit_preconditions(&track).map_err(|e| format!("Cannot fit {label}: {e}"))?;
        let job = self.bench_fit_job(id, label, sigma_px)?;
        self.start_background_task(Operation::BENCH_FIT, id, job)
            .map(Some)
    }

    /// Put the track called `label` into `stage`, on a worker thread.
    ///
    /// Setting the stage a track is already at changes nothing, so it starts no
    /// task and pushes no version.
    ///
    /// **What the track alone decides is decided here**, through
    /// [`sfmtool_core::bench::set_stage_preconditions`]: too few `in`
    /// observations to triangulate from, or a downgrade of a track carrying no
    /// patch frame or no position. Those are refusals of the gesture, in the
    /// caller's own hand, rather than a task that decodes a dozen photographs
    /// and then fails for a reason that was knowable before it started.
    pub(crate) fn start_bench_stage(
        &mut self,
        id: ReconId,
        label: &str,
        stage: StageKind,
    ) -> Result<Option<u64>, String> {
        self.start_bench_stage_at(id, label, stage, None)
    }

    /// [`Self::start_bench_stage`], with the upgrade classifying at `sigma_px`
    /// when it is given, as [`Self::start_bench_fit_at`] does.
    pub(crate) fn start_bench_stage_at(
        &mut self,
        id: ReconId,
        label: &str,
        stage: StageKind,
        sigma_px: Option<f64>,
    ) -> Result<Option<u64>, String> {
        // Before the no-effect answer: on a view-only bench no stage step is
        // offered, so none is reported as one that happened to change nothing.
        let lead = format!("Cannot set the stage of {label}: ");
        if let Some(why) = self.bench_view_only_refusal(id, ViewOnlyStep::Track) {
            let why = led(&lead, &lead, why);
            self.action_log.fail(Kind::Bench, why.clone());
            return Err(why);
        }
        if self
            .bench_track(id, label)
            .is_some_and(|track| track.stage_kind() == stage)
        {
            self.no_effect(format!(
                "Set {label} to the {stage} stage: no effect, it is at that stage already"
            ));
            return Ok(None);
        }
        let outcome = self
            .begin_bench_stage(id, label, stage, sigma_px)
            .map_err(|why| led(&lead, &lead, why));
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Bench, message.clone());
        }
        outcome
    }

    /// The stage change up to the moment the worker has it, so that everything
    /// this can refuse is refused before a photograph is read.
    fn begin_bench_stage(
        &mut self,
        id: ReconId,
        label: &str,
        stage: StageKind,
        sigma_px: Option<f64>,
    ) -> Result<Option<u64>, String> {
        let (_, _, track) = self.bench_step_target(id, label)?;
        bench::set_stage_preconditions(&track, stage)
            .map_err(|e| format!("Cannot set the stage of {label}: {e}"))?;
        let job = self.bench_stage_job(id, label, stage, sigma_px)?;
        self.start_background_task(Operation::BENCH_SET_STAGE, id, job)
            .map(Some)
    }

    /// Estimate the normal of the track called `label` by `step` and turn its
    /// patch to it, on a worker thread.
    ///
    /// The normal steps of `specs/core/bench/editable-track.md` § "Estimating
    /// the normal" that Track View offers, one per [`NormalStep`]. Each moves
    /// the patch's normal and leaves its centre, and each ends, as a fit does,
    /// with the track read back and its bitmap rendered again.
    ///
    /// **What the track alone decides is decided here**, through
    /// [`sfmtool_core::bench::normal_preconditions`], for the reason
    /// [`Self::start_bench_fit`] gives, and so are the piece count and the
    /// overlap, which need no photograph to judge.
    pub(crate) fn start_bench_normal(
        &mut self,
        id: ReconId,
        label: &str,
        step: NormalStep,
    ) -> Result<Option<u64>, String> {
        let lead = format!("Cannot {} {label}: ", step.verb());
        let outcome = self
            .begin_bench_normal(id, label, step)
            .map_err(|why| led(&lead, &lead, why));
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Bench, message.clone());
        }
        outcome
    }

    /// The normal step up to the moment the worker has it, so that everything
    /// this can refuse is refused before a photograph is read.
    fn begin_bench_normal(
        &mut self,
        id: ReconId,
        label: &str,
        step: NormalStep,
    ) -> Result<Option<u64>, String> {
        let (_, _, track) = self.bench_step_target(id, label)?;
        bench::normal_preconditions(&track)
            .and_then(|()| step.check())
            .map_err(|e| format!("Cannot {} {label}: {e}", step.verb()))?;
        let job = self.bench_normal_job(id, label, step)?;
        self.start_background_task(step.operation(), id, job)
            .map(Some)
    }

    /// Search the node's SIFT index from one observation of the track
    /// called `label`, on a worker thread.
    ///
    /// The step that grows a track by more than one sighting at a time: the
    /// keypoints around the observation are looked up in the index, the images
    /// whose hits agree on a warp are found, and each one the track does not
    /// already name becomes a candidate seeded by that warp
    /// (`specs/core/bench/editable-track.md` § "Searching the descriptor
    /// index").
    ///
    /// **What the track, the index and the `.sift` file decide is decided
    /// here**, in the caller's own hand: no index open, an observation with no
    /// place in its photograph, an image whose keypoints cannot be read. The
    /// worker is left with the forest reads, which are the part that can take a
    /// while.
    ///
    /// `radius_px` is the constellation's radius in the searched image's own
    /// pixels; `None` takes the radius that holds about fifty of that image's
    /// keypoints, which is the size the query is worth asking at
    /// (`specs/core/features/kdf-constellation-query.md`).
    pub(crate) fn start_bench_descriptor_search(
        &mut self,
        id: ReconId,
        label: &str,
        observation: usize,
        radius_px: Option<f64>,
        min_inliers: Option<usize>,
    ) -> Result<Option<u64>, String> {
        let lead = format!("Cannot search {label}: ");
        let outcome = self
            .begin_bench_search(id, label, observation, radius_px, min_inliers)
            .map_err(|why| led(&lead, &lead, why));
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Bench, message.clone());
        }
        outcome
    }

    /// Search every camera from one observation's reference appearance and
    /// the track-stage patch, on a worker thread.
    pub(crate) fn start_bench_geometry_search(
        &mut self,
        id: ReconId,
        label: &str,
        observation: usize,
    ) -> Result<Option<u64>, String> {
        let lead = format!("Cannot find geometry matches for {label}: ");
        let outcome = self
            .begin_bench_geometry_search(id, label, observation)
            .map_err(|why| led(&lead, &lead, why));
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Bench, message.clone());
        }
        outcome
    }

    fn begin_bench_geometry_search(
        &mut self,
        id: ReconId,
        label: &str,
        observation: usize,
    ) -> Result<Option<u64>, String> {
        let job = self.bench_geometry_search_job(id, label, observation)?;
        self.start_background_task(Operation::BENCH_GEOMETRY_SEARCH, id, job)
            .map(Some)
    }

    /// Why geometry search cannot run from this row, or `None` when it can.
    pub(crate) fn bench_geometry_search_refusal(
        &self,
        id: ReconId,
        label: &str,
        observation: usize,
    ) -> Option<String> {
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::Track) {
            return Some(why);
        }
        let track = self.bench_track(id, label)?;
        let Some(row) = track.observations.get(observation) else {
            return Some(format!("{label} has no observation {observation}."));
        };
        let Stage::Track(payload) = &track.stage else {
            return Some("Geometry search is available only at the track stage.".to_string());
        };
        if payload.patch_frame.is_none() {
            return Some("This track has no patch yet; fit it first.".to_string());
        }
        if row.site().is_none() {
            return Some(
                "Nothing says where this observation sits, so it has no reference appearance."
                    .to_string(),
            );
        }
        None
    }

    /// The geometry search as a background job, owning the track, poses,
    /// cameras, and every image source it reads.
    pub(crate) fn bench_geometry_search_job(
        &mut self,
        id: ReconId,
        label: &str,
        observation: usize,
    ) -> Result<Job, String> {
        if let Some(why) = self.bench_geometry_search_refusal(id, label, observation) {
            return Err(why);
        }
        let (edited, track, sources) = self.bench_geometry_search_inputs(id, label)?;
        let label = label.to_string();
        Ok(Box::new(move |progress| {
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let [p_decode, p_work] = progress.split(DECODE_AND_STEP);
            let decoded = match sources.decode(&p_decode) {
                Ok(decoded) => decoded,
                Err(_) if progress.is_cancelled() => return Finished::Cancelled,
                Err(e) => {
                    return Finished::Failed(format!(
                        "Cannot find geometry matches for {label}: {e}"
                    ))
                }
            };
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let views = decoded.views();
            let pool = RegionPool::for_kernel_call();
            let searched = bench::search_geometry(
                &track,
                observation,
                &edited,
                &views,
                &pool,
                &GeometrySearchOptions::default(),
                &p_work,
            );
            note_region_reads(&p_work, &pool);
            match searched {
                Err(sfmtool_core::bench::GeometrySearchError::Cancelled) => Finished::Cancelled,
                Err(e) => {
                    Finished::Failed(format!("Cannot find geometry matches for {label}: {e}"))
                }
                Ok((grown, report)) => Finished::BenchTrack {
                    version_label: report.to_string(),
                    text: format!("{label}: {report}"),
                    label,
                    track: Box::new(grown),
                },
            }
        }))
    }

    /// The search up to the moment the worker has it.
    fn begin_bench_search(
        &mut self,
        id: ReconId,
        label: &str,
        observation: usize,
        radius_px: Option<f64>,
        min_inliers: Option<usize>,
    ) -> Result<Option<u64>, String> {
        let job = self.bench_search_job(id, label, observation, radius_px, min_inliers)?;
        self.start_background_task(Operation::BENCH_SEARCH, id, job)
            .map(Some)
    }

    /// Why the search cannot run from `observation` of `label`, or `None`.
    ///
    /// What greys the table's context-menu entry with a sentence, and what the
    /// step itself asks, so the menu and the step cannot disagree.
    pub(crate) fn bench_search_refusal(
        &self,
        id: ReconId,
        label: &str,
        observation: usize,
    ) -> Option<String> {
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::Track) {
            return Some(why);
        }
        if let Some(why) = self.sift_index_search_refusal(id) {
            return Some(why);
        }
        let track = self.bench_track(id, label)?;
        let row = track.observations.get(observation)?;
        let node = self.node(id)?;
        let path = node.recon().sift_path_for_image(row.image as usize);
        if !path.is_file() {
            return Some(format!(
                "{} has no readable .sift file, so there are no keypoints to search from.",
                self.image_name(ImageRef::new(id, row.image as usize))
            ));
        }
        None
    }

    /// The search itself, as a function of the `Progress` it reports through.
    ///
    /// The searched image's keypoints are read **here**, through the viewer's
    /// own feature cache, for the reason the draft gives: the viewer already
    /// holds every image's positions and shapes for the overlay, and a second
    /// reading of the same file per gesture would be a second cache. What
    /// crosses to the worker is that keypoint set, a clone of the track, and a
    /// clone of the forest handle -- the forest owns its own query pool and
    /// block cache, so the clone is a handle and not a copy.
    pub(crate) fn bench_search_job(
        &mut self,
        id: ReconId,
        label: &str,
        observation: usize,
        radius_px: Option<f64>,
        min_inliers: Option<usize>,
    ) -> Result<Job, String> {
        if let Some(why) = self.bench_search_refusal(id, label, observation) {
            return Err(why);
        }
        let (_, _, track) = self.bench_step_target(id, label)?;
        let row = track
            .observations
            .get(observation)
            .ok_or_else(|| format!("{label} has no observation {observation}."))?;
        let image = ImageRef::new(id, row.image as usize);
        let forest = Arc::clone(
            &self
                .sift_index(id)
                .ok_or_else(|| "No SIFT index is open.".to_string())?
                .forest,
        );
        let keypoints = self.image_keypoints(image)?;
        let radius_px = match radius_px {
            Some(radius) => radius as f32,
            None => self.default_search_radius_px(image, keypoints.len()),
        };
        let options = SearchOptions {
            radius_px,
            min_inliers: min_inliers.unwrap_or(SearchOptions::default().min_inliers),
            ..SearchOptions::default()
        };
        let track = (*track).clone();
        let label = label.to_string();
        Ok(Box::new(move |progress| {
            match bench::search_descriptors(
                &track,
                observation,
                &keypoints,
                &forest,
                &options,
                progress,
            ) {
                Err(sfmtool_core::bench::SearchError::Cancelled) => Finished::Cancelled,
                Err(e) => Finished::Failed(format!("Cannot search {label}: {e}")),
                Ok((grown, report)) => Finished::BenchTrack {
                    // The report is one sentence and it is the whole of what
                    // the step did, so the version wears it as its label and
                    // the row is that sentence under the item's name.
                    version_label: report.to_string(),
                    text: format!("{label}: {report}"),
                    label,
                    track: Box::new(grown),
                },
            }
        }))
    }

    /// Every keypoint of `image`, through the viewer's own feature cache.
    pub(crate) fn image_keypoints(&mut self, image: ImageRef) -> Result<ImageKeypoints, String> {
        let name = self.image_name(image);
        let AppState {
            scene, sift_cache, ..
        } = self;
        let node = crate::scene::node_by_id(scene, image.recon)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        // The whole file: a constellation is taken from a radius of the image
        // rather than from the first few features, so a prefix would silently
        // search a different patch.
        let cached = crate::state::ensure_sift_cached(
            sift_cache,
            node.recon(),
            image,
            usize::MAX,
            &sfmtool_core::progress::Progress::none(),
        )
        .ok_or_else(|| format!("No .sift file could be read for {name}."))?;
        Ok(ImageKeypoints {
            positions: cached.positions_xy.clone(),
            affine_shapes: cached.affine_shapes.clone(),
        })
    }

    /// The constellation radius an image gets when nobody names one: the radius
    /// that holds about fifty of its keypoints, read off its own sensor size
    /// and its own keypoint count.
    fn default_search_radius_px(&self, image: ImageRef, keypoint_count: usize) -> f32 {
        let dimensions = self.node(image.recon).and_then(|node| {
            let recon = node.recon();
            let entry = recon.image_set.images.get(image.index())?;
            // The shared camera's size, which is the image's: an intrinsic
            // adjustment moves the focal and the principal point, not the size.
            let camera = recon.image_set.cameras.get(entry.camera_index as usize)?;
            Some((camera.width, camera.height))
        });
        match dimensions {
            Some((width, height)) => sfmtool_core::features::kdforest::radius_for_feature_count(
                width,
                height,
                keypoint_count,
                SEARCH_TARGET_FEATURES,
            ),
            None => bench::DEFAULT_RADIUS_PX,
        }
    }

    /// The evaluation itself, as a function of the `Progress` it polls its
    /// cancellation through: what [`crate::bench::live`] runs on its worker.
    ///
    /// Everything it captures is an input of the evaluation, which is what
    /// [`crate::bench::live`]'s `Inputs` holds to say whether a track's
    /// measurements are current: the track, the value at the cursor (its
    /// poses and camera intrinsics). The search radius is the track's own
    /// `max_shift_px`, so it is part of the track. The photographs are decoded
    /// on the worker, from the tiles the photograph cache keeps where it has
    /// them.
    ///
    /// A track-stage track with a patch frame and no patch bitmap also gets
    /// its bitmap rendered where it stands (`bench::render_bitmap_in_place`), which
    /// moves nothing either. So a tilt, a resize, a spin or a move of the
    /// patch, each of which drops the bitmap, gets it back from the
    /// photographs as the patch now lies, without waiting for a fit.
    pub(crate) fn bench_evaluate_job(
        &mut self,
        id: ReconId,
        label: &str,
    ) -> Result<live::EvaluationJob, String> {
        let (edited, track, sources) = self.bench_photometric_inputs(id, label)?;
        Ok(evaluate_job(label.to_string(), edited, track, sources))
    }

    /// What a photometric reading of `track` on `id` needs: the value at the
    /// cursor and where one view per image of the node is to come from.
    ///
    /// The images the worker will decode are the ones the track's observations
    /// name. Every other entry becomes a one-pixel placeholder, which no kernel
    /// samples, because the kernels index the view slice by image index.
    /// Refused while a background task holds the node.
    pub(crate) fn track_photometric_inputs(
        &self,
        id: ReconId,
        track: &EditableTrack,
    ) -> Result<(EditedReconstruction, crate::state::edits::ViewSources), String> {
        if let Some(why) = self.busy_refusal(id) {
            return Err(why);
        }
        let node = self
            .node(id)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        let edited = node.edited().clone();
        let mut needed: Vec<usize> = track
            .observations
            .iter()
            .map(|o| o.image as usize)
            .collect();
        needed.sort_unstable();
        needed.dedup();
        let sources = self.view_sources_for(id, &needed)?;
        Ok((edited, sources))
    }
}

/// Which of the five normal steps [`AppState::start_bench_normal`] runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum NormalStep {
    /// *Finite Diff Normal*: a row of pieces along each axis, cut as the
    /// settings say, and the normal across the two lines through them.
    FiniteDifference(SplitSettings),
    /// *Grid Plane Normal*: a grid of pieces over the whole patch, cut as the
    /// settings say, and the normal of the plane through them.
    GridPlane(SplitSettings),
    /// *Grown Plane Normal*: the one plane the views agree on, fitted to the
    /// photographs view by view (`sfmtool_core::bench::grown_plane_normal`).
    /// Like the other two it turns the patch about its centre and moves no
    /// keypoint.
    GrownPlane,
    /// *Pairwise Flow Normal*: the plane fitted to the optical flow between
    /// pairs of the views rendered on a common plane, over the largest disc
    /// on which the pairs agree (`sfmtool_core::bench::pairwise_flow_normal`).
    /// It too turns the patch about its centre and moves no keypoint.
    PairwiseFlow,
    /// *Masked Plane Normal*: Grown Plane Normal first, then a plane fitted
    /// to only the cells of a square three half-extents wide that lie on it
    /// (`sfmtool_core::bench::masked_plane_normal`). It starts from the cell
    /// state the track's last Masked Plane Normal left, while the track still
    /// has the patch frame that step left it at
    /// ([`masked_plane_states::MaskedPlaneStates`]). It too turns the patch
    /// about its centre and moves no keypoint.
    MaskedPlane,
}

impl NormalStep {
    /// The background operation the step runs as.
    fn operation(&self) -> Operation {
        match self {
            NormalStep::FiniteDifference(_) => Operation::BENCH_FINITE_DIFFERENCE_NORMAL,
            NormalStep::GridPlane(_) => Operation::BENCH_GRID_PLANE_NORMAL,
            NormalStep::GrownPlane => Operation::BENCH_GROWN_PLANE_NORMAL,
            NormalStep::PairwiseFlow => Operation::BENCH_PAIRWISE_FLOW_NORMAL,
            NormalStep::MaskedPlane => Operation::BENCH_MASKED_PLANE_NORMAL,
        }
    }

    /// The verb a refusal's sentence is built on: "Cannot {verb} {label}".
    fn verb(&self) -> &'static str {
        match self {
            NormalStep::FiniteDifference(_) => "take the finite-difference normal of",
            NormalStep::GridPlane(_) => "take the grid-plane normal of",
            NormalStep::GrownPlane => "take the grown-plane normal of",
            NormalStep::PairwiseFlow => "take the pairwise-flow normal of",
            NormalStep::MaskedPlane => "take the masked-plane normal of",
        }
    }

    /// The history row the step's version is labelled with.
    fn version_label(&self, label: &str) -> String {
        match self {
            NormalStep::FiniteDifference(split) => format!(
                "Finite-difference normal of {label} ({} pieces along each axis, {:.0}% overlap)",
                split.pieces, split.overlap_percent
            ),
            NormalStep::GridPlane(split) => format!(
                "Grid-plane normal of {label} ({}x{} pieces, {:.0}% overlap)",
                split.pieces, split.pieces, split.overlap_percent
            ),
            NormalStep::GrownPlane => format!("Grown-plane normal of {label}"),
            NormalStep::PairwiseFlow => format!("Pairwise-flow normal of {label}"),
            NormalStep::MaskedPlane => format!("Masked-plane normal of {label}"),
        }
    }

    /// The half of the step's validation that is about its settings.
    fn check(&self) -> Result<(), bench::NormalError> {
        match self {
            NormalStep::FiniteDifference(split) | NormalStep::GridPlane(split) => split.check(),
            NormalStep::GrownPlane | NormalStep::PairwiseFlow | NormalStep::MaskedPlane => Ok(()),
        }
    }
}

/// How *Finite Diff Normal* and *Grid Plane Normal* cut the patch: Track
/// View's *per axis* and *overlap* boxes.
///
/// A tool setting, like *Lock*: it says what the next press will do rather
/// than anything about the track, so changing it is no step and pushes no
/// version.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SplitSettings {
    /// How many pieces along each of the patch's in-plane axes.
    pub(crate) pieces: usize,
    /// How much neighbouring pieces overlap, in percent of a piece's side.
    pub(crate) overlap_percent: f64,
}

impl Default for SplitSettings {
    fn default() -> Self {
        Self {
            pieces: bench::normal::MIN_PIECES,
            overlap_percent: 0.0,
        }
    }
}

impl SplitSettings {
    /// The core options these settings stand for.
    fn options(&self, layout: PieceLayout) -> FiniteDifferenceOptions {
        FiniteDifferenceOptions {
            layout,
            pieces: self.pieces,
            overlap: self.overlap_percent / 100.0,
            ..FiniteDifferenceOptions::default()
        }
    }

    /// Core's own judgement of the settings, asked without a photograph: the
    /// step refuses the same values with the same sentences.
    fn check(&self) -> Result<(), bench::NormalError> {
        self.options(PieceLayout::Cross).check()
    }
}

/// The patch-grid resolution `R` the bench's track-stage readings of `recon`
/// are in: the edge of its patch bitmaps where it stores them, else the
/// evaluation's own (`EvaluateOptions::patch_resolution`, under the options
/// [`evaluate_job`] runs with).
///
/// A row's patch zoom is stated per grid px at this `R`
/// (`crate::track_view::body::patch_jacobian`), so it is in the unit of the
/// shift and the self-similarity radius beside it. The Track View's display
/// tile is rendered at its own resolution, which no number depends on.
pub(crate) fn patch_resolution(recon: &sfmtool_core::SfmrReconstruction) -> u32 {
    EvaluateOptions::default().patch_resolution(recon)
}

/// The reference in use on a track-stage track: the row its stored bitmap is
/// rendered from, or `None` where it has no bitmap, where the bitmap is the
/// render of no row (a fused mean an older file stores, or a bitmap for
/// judging), and at the cluster stage. Track View's
/// *Reference* column marks it, and the wire's `stage_data` names it
/// `reference_observation`.
pub(crate) fn reference_in_use(track: &EditableTrack) -> Option<usize> {
    track
        .track()
        .and_then(|payload| payload.bitmap.as_ref().and(payload.reference))
}

/// The row the reference-view rule picked at the track's last evaluation, or
/// `None` where it picked none or nothing has evaluated the track. While the
/// reference's row is pinned this can differ from [`reference_in_use`];
/// unpinning that row, or *Set as reference* on this one, makes the two agree.
/// The wire names it `reference_view_observation`.
pub(crate) fn reference_view_pick(track: &EditableTrack) -> Option<usize> {
    track.reference_view_pick()
}

/// The sampler choice the bench's evaluation renders each view's tile with
/// (`EvaluateOptions::localize`'s `sampler`, under the options
/// [`evaluate_job`] runs with): the sampler rule by default.
///
/// Track View draws a row's tile with the sampler this picks for the row's
/// Jacobian, and `get_bench_track` and `get_point` report it, so what the
/// viewer shows is what the bench used.
pub(crate) fn sampler_choice() -> sfmtool_core::camera::sampler::SamplerChoice {
    EvaluateOptions::default().localize.sampler
}

/// The evaluation of `track` as a function of the `Progress` it polls its
/// cancellation through: what [`AppState::bench_evaluate_job`] hands the live
/// evaluation for a bench track, and what the viewed track's evaluation runs
/// ([`viewed`]). `label` names the track in a failure's sentence.
pub(crate) fn evaluate_job(
    label: String,
    edited: EditedReconstruction,
    track: EditableTrack,
    sources: crate::state::edits::ViewSources,
) -> live::EvaluationJob {
    let options = EvaluateOptions::default();
    Box::new(move |progress| {
        // The decode is seconds of file reads with no poll of its own, so
        // the flag is read on either side of it: a cancel during it is
        // answered the moment it returns rather than after the kernels have
        // run as well.
        if progress.is_cancelled() {
            return live::Measured::Cancelled;
        }
        let [p_decode, p_work] = progress.split(DECODE_AND_STEP);
        let decoded = match sources.decode(&p_decode) {
            Ok(decoded) => decoded,
            Err(_) if progress.is_cancelled() => return live::Measured::Cancelled,
            Err(e) => return live::Measured::Failed(format!("Cannot evaluate {label}: {e}")),
        };
        if progress.is_cancelled() {
            return live::Measured::Cancelled;
        }
        let views = decoded.views();
        let pool = RegionPool::for_kernel_call();
        // A step that drops the patch bitmap -- one that moves the patch, or
        // removes, re-sights or turns out the row it is the render of --
        // leaves the track without one. The photographs are decoded here
        // anyway, so the evaluation renders it again where the patch stands,
        // moving nothing, and scores every row against it, rather than leave
        // the track without one until a fit.
        let evaluated = bench::evaluate_rendering_bitmap(
            &track,
            &edited,
            &views,
            &pool,
            &options,
            &FitOptions::default(),
            &p_work,
        );
        note_region_reads(&p_work, &pool);
        match evaluated {
            Ok((measured, report)) => {
                live::Measured::Track(Box::new(measured), (report.turned_in, report.turned_out))
            }
            Err(sfmtool_core::bench::EvaluateError::Cancelled) => live::Measured::Cancelled,
            Err(e) => live::Measured::Failed(format!("Cannot evaluate {label}: {e}")),
        }
    })
}

impl AppState {
    /// The fit itself, as a function of the `Progress` it reports through.
    ///
    /// Reachable from the crate's tests as well as from the step, so the test
    /// that holds [`Operation::BENCH_FIT`]'s cancellable declaration to its
    /// claim runs the real work rather than a stand-in for it.
    pub(crate) fn bench_fit_job(
        &mut self,
        id: ReconId,
        label: &str,
        sigma_px: Option<f64>,
    ) -> Result<Job, String> {
        let (edited, track, sources) = self.bench_photometric_inputs(id, label)?;
        let label = label.to_string();
        let options = FitOptions {
            sigma_px,
            ..FitOptions::default()
        };
        Ok(Box::new(move |progress| {
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let [p_decode, p_work] = progress.split(DECODE_AND_STEP);
            let decoded = match sources.decode(&p_decode) {
                Ok(decoded) => decoded,
                Err(_) if progress.is_cancelled() => return Finished::Cancelled,
                Err(e) => return Finished::Failed(format!("Cannot fit {label}: {e}")),
            };
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let views = decoded.views();
            let pool = RegionPool::for_kernel_call();
            let fitted = bench::fit(&track, &edited, &views, &pool, &options, &p_work);
            note_region_reads(&p_work, &pool);
            match fitted {
                Err(sfmtool_core::bench::FitError::Cancelled) => Finished::Cancelled,
                Err(e) => Finished::Failed(format!("Cannot fit {label}: {e}")),
                Ok((fitted, report)) => Finished::BenchTrack {
                    // The version label carries the classification, because
                    // finite-versus-at-infinity is the fit's real outcome on a
                    // distant track and a history row reading only "Fitted X"
                    // hides the one thing a person scrolling it is looking for.
                    // The counts stay in the Action Log's own text, which is the
                    // whole report.
                    version_label: match &report.classification {
                        Some(call) => format!("Fitted {label}: {call}"),
                        None => format!("Fitted {label}"),
                    },
                    text: format!("Fitted {label}: {report}"),
                    label,
                    track: Box::new(fitted),
                },
            }
        }))
    }

    /// The stage change itself, as a function of the `Progress` it reports
    /// through. Crate-visible for the reason [`AppState::bench_evaluate_job`]
    /// is.
    pub(crate) fn bench_stage_job(
        &mut self,
        id: ReconId,
        label: &str,
        stage: StageKind,
        sigma_px: Option<f64>,
    ) -> Result<Job, String> {
        let (edited, track, sources) = self.bench_photometric_inputs(id, label)?;
        let label = label.to_string();
        Ok(Box::new(move |progress| {
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let [p_decode, p_work] = progress.split(DECODE_AND_STEP);
            let decoded = match sources.decode(&p_decode) {
                Ok(decoded) => decoded,
                Err(_) if progress.is_cancelled() => return Finished::Cancelled,
                Err(e) => return Finished::Failed(format!("Cannot set the stage of {label}: {e}")),
            };
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let views = decoded.views();
            let pool = RegionPool::for_kernel_call();
            let staged = bench::set_stage(
                &track,
                &edited,
                &views,
                &pool,
                stage,
                &FitOptions {
                    sigma_px,
                    ..FitOptions::default()
                },
                &p_work,
            );
            note_region_reads(&p_work, &pool);
            match staged {
                Err(sfmtool_core::bench::StageError::Fit(
                    sfmtool_core::bench::FitError::Cancelled,
                )) => Finished::Cancelled,
                Err(e) => Finished::Failed(format!("Cannot set the stage of {label}: {e}")),
                Ok((staged, report)) => {
                    // The stage phrase is written once, here, and what core
                    // adds is the clause that follows it: a report printed
                    // whole would state the stage a second time.
                    let version_label = format!("Set {label} to the {stage} stage");
                    Finished::BenchTrack {
                        text: format!("{version_label}{}", report.detail()),
                        version_label,
                        label,
                        track: Box::new(staged),
                    }
                }
            }
        }))
    }

    /// A normal step itself, as a function of the `Progress` it reports
    /// through. Crate-visible for the reason [`AppState::bench_fit_job`] is.
    pub(crate) fn bench_normal_job(
        &mut self,
        id: ReconId,
        label: &str,
        step: NormalStep,
    ) -> Result<Job, String> {
        let (edited, track, sources) = self.bench_photometric_inputs(id, label)?;
        let label = label.to_string();
        // Masked Plane Normal starts from the state the track's last one left,
        // where the track is still where that one left it, and replaces it
        // with the state this one leaves.
        let states = self.masked_plane_states.clone();
        let warm_start = match step {
            NormalStep::MaskedPlane => states.for_track(id, &label, &track),
            _ => None,
        };
        Ok(Box::new(move |progress| {
            let failed = |e: &dyn std::fmt::Display| {
                Finished::Failed(format!("Cannot {} {label}: {e}", step.verb()))
            };
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let [p_decode, p_work] = progress.split(DECODE_AND_STEP);
            let decoded = match sources.decode(&p_decode) {
                Ok(decoded) => decoded,
                Err(_) if progress.is_cancelled() => return Finished::Cancelled,
                Err(e) => return failed(&e),
            };
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let views = decoded.views();
            let pool = RegionPool::for_kernel_call();
            let outcome = match &step {
                NormalStep::FiniteDifference(split) => bench::finite_difference_normal(
                    &track,
                    &edited,
                    &views,
                    &pool,
                    &split.options(PieceLayout::Cross),
                    &p_work,
                ),
                NormalStep::GridPlane(split) => bench::finite_difference_normal(
                    &track,
                    &edited,
                    &views,
                    &pool,
                    &split.options(PieceLayout::Grid),
                    &p_work,
                ),
                NormalStep::GrownPlane => bench::grown_plane_normal(
                    &track,
                    &edited,
                    &views,
                    &pool,
                    &GrownPlaneNormalOptions::default(),
                    &p_work,
                ),
                NormalStep::PairwiseFlow => bench::pairwise_flow_normal(
                    &track,
                    &edited,
                    &views,
                    &pool,
                    &PairwiseFlowNormalOptions::default(),
                    &p_work,
                ),
                NormalStep::MaskedPlane => bench::masked_plane_normal(
                    &track,
                    &edited,
                    &views,
                    &pool,
                    &MaskedPlaneNormalOptions {
                        warm_start,
                        ..MaskedPlaneNormalOptions::default()
                    },
                    &p_work,
                ),
            };
            note_region_reads(&p_work, &pool);
            match outcome {
                Err(NormalError::Cancelled) => Finished::Cancelled,
                Err(e) => failed(&e),
                Ok((turned, report)) => {
                    if let NormalEstimate::MaskedPlane(fit) = &report.estimate {
                        states.keep(id, &label, &turned, fit.state.clone());
                    }
                    let version_label = step.version_label(&label);
                    Finished::BenchTrack {
                        text: format!("{version_label}: {report}"),
                        version_label,
                        label,
                        track: Box::new(turned),
                    }
                }
            }
        }))
    }

    /// What a photometric bench step needs: the value at the cursor, the track,
    /// and where one view per image of the node is to come from
    /// ([`Self::track_photometric_inputs`]).
    fn bench_photometric_inputs(
        &mut self,
        id: ReconId,
        label: &str,
    ) -> Result<
        (
            EditedReconstruction,
            EditableTrack,
            crate::state::edits::ViewSources,
        ),
        String,
    > {
        if let Some(why) = self.busy_refusal(id) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let node = &self.scene[index];
        let track = node
            .history
            .current_bench()
            .track(label)
            .ok_or_else(|| self.no_such_track(id, label))?;
        let track = (**track).clone();
        let (edited, sources) = self.track_photometric_inputs(id, &track)?;
        Ok((edited, track, sources))
    }

    /// The geometry search can match any image of the node, unlike an
    /// evaluation whose kernels visit only images the track already names. It
    /// reads the photographs of the track's own images and of every image in
    /// which [`view_could_see_patch`] holds for the track's patch, through the
    /// surface the search renders it through
    /// ([`GeometrySearchOptions::render_surface`]): the view selection tests
    /// that same predicate before it reads a view's pixels, so the images left
    /// out become one-pixel placeholders it never samples. A track with no
    /// patch is refused before this runs; were it to reach here, every image
    /// is read.
    ///
    /// [`view_could_see_patch`]: sfmtool_core::patch::view_selection::view_could_see_patch
    fn bench_geometry_search_inputs(
        &mut self,
        id: ReconId,
        label: &str,
    ) -> Result<
        (
            EditedReconstruction,
            EditableTrack,
            crate::state::edits::ViewSources,
        ),
        String,
    > {
        if let Some(why) = self.busy_refusal(id) {
            return Err(why);
        }
        let node = self
            .node(id)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        let track = node
            .history
            .current_bench()
            .track(label)
            .ok_or_else(|| self.no_such_track(id, label))?;
        let track = (**track).clone();
        let edited = node.edited().clone();
        let surface = GeometrySearchOptions::default().render_surface(&track, &edited);
        let image_set = &node.recon().image_set;
        let patch_frame = match &track.stage {
            Stage::Track(payload) => payload.patch_frame.as_ref(),
            Stage::Cluster(_) => None,
        };
        let needed: Vec<usize> = match patch_frame {
            None => (0..image_set.images.len()).collect(),
            Some(patch) => {
                let own: std::collections::BTreeSet<usize> = track
                    .observations
                    .iter()
                    .map(|o| o.image as usize)
                    .collect();
                image_set
                    .images
                    .iter()
                    .enumerate()
                    .filter(|&(i, image)| {
                        own.contains(&i)
                            || crate::scene::image_intrinsics(image_set, i).is_none_or(|camera| {
                                sfmtool_core::patch::view_selection::view_could_see_patch(
                                    patch,
                                    surface.as_ref().map(|s| s.heights()),
                                    &camera,
                                    &crate::scene::cam_from_world(image),
                                )
                            })
                    })
                    .map(|(i, _)| i)
                    .collect()
            }
        };
        let sources = self.view_sources_for(id, &needed)?;
        Ok((edited, track, sources))
    }

    /// Where `track`'s origin point sits in the version at `node`'s cursor, or
    /// `None` when it has no origin or the point it named is gone.
    ///
    /// The origin names a version by the serial the viewer minted for it, so
    /// the walk is the node's own version graph -- the same walk a copied point
    /// id takes ([`crate::point_ids`]), and defined across an undo, a redo and
    /// a discarded redo tail alike.
    pub(crate) fn resolved_origin(&self, node: &SceneNode, track: &EditableTrack) -> Option<u32> {
        let origin = track.origin?;
        let from = node
            .history
            .all_serials()
            .into_iter()
            .find(|serial| serial.as_u64() == origin.version)?;
        let to = node.history.current_version().serial;
        let index = node.history.follow(from, to, origin.point).ok()?;
        node.edited().point(index).is_some().then_some(index)
    }

    /// Write the row for a step that had no effect, and push no version.
    ///
    /// The other half of [`Self::push_bench_step`], and the whole of what a
    /// no-effect step does. The row carries no `(v3 -> v4)`, there being no
    /// transition to name, and it is not a failure: nothing was refused, and the
    /// answer to "what happened" is that what was asked for was already so.
    /// `specs/gui/bench.md` section "The wire" states the contract the reply
    /// shares.
    fn no_effect(&mut self, text: String) {
        self.action_log.record(Kind::Bench, text);
    }

    /// Push one bench step as the node's next version and write its row.
    ///
    /// The focused item is unfocused when the step took it off the bench
    /// ([`Self::settle_focused_item`]).
    fn push_bench_step(&mut self, index: usize, bench: Bench, text: String) {
        self.push_bench_step_reported(index, bench, text, None);
    }

    /// [`Self::push_bench_step`], with the operation's own progress detail
    /// and start time for the row, as a file load reports its warnings.
    fn push_bench_step_reported(
        &mut self,
        index: usize,
        bench: Bench,
        text: String,
        report: Option<(Instant, Vec<Detail>)>,
    ) {
        let node = &mut self.scene[index];
        let id = node.id;
        let serial = node.history.push_bench(Arc::new(bench), text.clone());
        let parent = version_before(node, serial);
        let text = version_step_text(&text, parent, serial);
        match report {
            Some((started, detail)) => {
                self.action_log
                    .record_done(Kind::Bench, started, text, detail);
            }
            None => self.action_log.record(Kind::Bench, text),
        }
        self.settle_focused_item(id);
    }

    /// The node, its bench and the track a step on one item acts on.
    fn bench_step_target(
        &self,
        id: ReconId,
        label: &str,
    ) -> Result<(usize, Arc<Bench>, Arc<EditableTrack>), String> {
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::Track) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let bench = Arc::clone(self.scene[index].history.current_bench());
        let track = match bench.get(label) {
            Some(BenchItem::Track(track)) => Arc::clone(track),
            Some(BenchItem::Measurement(_)) => return Err(measurement::not_a_track(label)),
            None => return Err(format!("Nothing on the bench is called {label}.")),
        };
        Ok((index, bench, track))
    }

    /// Where a seed puts an observation, with its `.sift` row read when it
    /// named one.
    ///
    /// The one place a feature index becomes a position and a shape, so the
    /// menu's pixel gesture and a caller holding a feature reach the same two
    /// numbers by the same route.
    /// The pixel a gesture named is brought inside the photograph here
    /// ([`sfmtool_core::bench::clamp_to_photograph`]), which is why the two
    /// seeding steps and the two wire tools behind them agree: a pointer dragged
    /// past the edge of the picture and a call carrying `[-500, -500]` name no
    /// place on it, and the nearest place they do name is the one the step takes.
    /// A `.sift` feature is already a row of that photograph and is never moved.
    fn seeded_at(&mut self, image: ImageRef, seed: &Seed) -> Result<SeededAt, String> {
        let placed = match *seed {
            Seed::Pixel { pixel, radius_px } => SeededAt {
                pixel,
                shape: radius_px.map(ClusterSeed::shape_from_radius_px),
                feature: None,
                clamped_from: None,
            },
            Seed::Affine { pixel, shape } => SeededAt {
                pixel,
                shape: Some(shape),
                feature: None,
                clamped_from: None,
            },
            Seed::Feature { feature } => {
                let (pixel, shape) = self.sift_feature(image, feature)?;
                return Ok(SeededAt {
                    pixel,
                    shape: Some(shape),
                    feature: Some(feature),
                    clamped_from: None,
                });
            }
        };
        let Some(camera) = self.image_intrinsics(image) else {
            return Ok(placed);
        };
        let (clamped_from, pixel) = sfmtool_core::bench::clamp_to_photograph(&camera, placed.pixel);
        Ok(SeededAt {
            pixel,
            clamped_from,
            ..placed
        })
    }

    /// The intrinsics of one camera image, its camera with its intrinsic
    /// adjustment applied, for the clamp and for anything else that needs the
    /// photograph's own extent.
    fn image_intrinsics(&self, image: ImageRef) -> Option<sfmtool_core::camera::CameraIntrinsics> {
        let image_set = &self.node(image.recon)?.recon().image_set;
        crate::scene::image_intrinsics(image_set, image.index()).map(std::borrow::Cow::into_owned)
    }

    /// Where one `.sift` feature sits and what keypoint frame it carries, read
    /// through the viewer's own feature cache.
    ///
    /// The cache the Image Detail overlay draws its ellipses from
    /// ([`crate::state::ensure_sift_cached`]), so a feature seeded here is the
    /// mark the person is looking at rather than a second reading of the file.
    /// The stored affine is already the cluster stage's own convention -- the
    /// detector's canonical keypoint frame mapped onto this image's pixels --
    /// so it is passed on as it stands.
    pub(crate) fn sift_feature(
        &mut self,
        image: ImageRef,
        feature: u32,
    ) -> Result<([f64; 2], [[f64; 2]; 2]), String> {
        let wanted = feature as usize;
        let name = self.image_name(image);
        // The cache is `&mut` while the reconstruction it reads from is `&`,
        // which is why the read is a free function over the two.
        let AppState {
            scene, sift_cache, ..
        } = self;
        let node = crate::scene::node_by_id(scene, image.recon)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        let cached = crate::state::ensure_sift_cached(
            sift_cache,
            node.recon(),
            image,
            wanted + 1,
            &sfmtool_core::progress::Progress::none(),
        )
        .ok_or_else(|| format!("No .sift file could be read for {name}."))?;
        let pixel = *cached.positions_xy.get(wanted).ok_or_else(|| {
            format!(
                "{name} has {} .sift features; there is no feature {feature}.",
                cached.positions_xy.len()
            )
        })?;
        let shape = cached.affine_shapes[wanted];
        Ok((
            [f64::from(pixel[0]), f64::from(pixel[1])],
            [
                [f64::from(shape[0][0]), f64::from(shape[0][1])],
                [f64::from(shape[1][0]), f64::from(shape[1][1])],
            ],
        ))
    }
}

/// The bench with `label`'s item replaced by `track`, leaving the order, the
/// label and the item's ID as they were.
fn install(bench: &Bench, label: &str, track: EditableTrack) -> Result<Bench, String> {
    bench
        .replace(label, BenchItem::Track(Arc::new(track)))
        .map_err(|e| format!("Cannot install that step: {e}"))
}

/// Whether `track` is a track-stage track with no patch frame, which is
/// what a point put on the bench from a `sift_files` reconstruction is.
fn lacks_patch_frame(track: &EditableTrack) -> bool {
    matches!(&track.stage, Stage::Track(payload) if payload.patch_frame.is_none())
}

/// `old`, a track with no patch frame, given the patch frame of `fresh`, a track
/// just built from the same point now that the point has one.
///
/// The stage (the patch frame, position, bitmap and colour) and the origin are
/// `fresh`'s. Everything the person can have changed on `old` is kept: its
/// thresholds, every observation's verdict and pin, and any observation that
/// was sighted elsewhere or added. An observation still where the point puts
/// it, in the same image at the same keypoint or at none the old item knew,
/// takes `fresh`'s measurement,
/// which may carry readings the old one could not. An item nobody edited
/// comes out as `fresh` with the item's own verdicts and thresholds, which are
/// the ones `fresh` was built with.
///
/// `fresh`'s bitmap is the render of its reference observation as `fresh`
/// holds that row. A kept row the person turned out drops the bitmap with its
/// reference, and a kept row sighted elsewhere drops the bitmap and keeps the
/// reference, as the same edits made on a track with a patch frame do, so the
/// next evaluation renders a bitmap from the rows the item holds.
fn with_patch_frame_of(old: &EditableTrack, fresh: &EditableTrack) -> EditableTrack {
    let keypoint = |o: &Observation| o.track.as_ref().and_then(|t| t.keypoint);
    // A keypoint the old item never knew (a node loaded without its keypoint
    // column) is not a sighting, so it does not hold the observation back.
    let unmoved = |kept: &Observation, made: &Observation| {
        keypoint(kept).is_none() || keypoint(kept) == keypoint(made)
    };
    let observations = old
        .observations
        .iter()
        .enumerate()
        .map(|(k, kept)| match fresh.observations.get(k) {
            Some(made)
                if made.image == kept.image
                    && made.provenance == kept.provenance
                    && unmoved(kept, made) =>
            {
                Observation {
                    verdict: kept.verdict,
                    pinned: kept.pinned,
                    ..made.clone()
                }
            }
            _ => kept.clone(),
        })
        .collect::<Vec<Observation>>();
    let mut stage = fresh.stage.clone();
    if let Stage::Track(payload) = &mut stage {
        payload.drop_bitmap_unless_in(&observations);
        if let Some(r) = payload.reference {
            let same_row = match (observations.get(r), fresh.observations.get(r)) {
                (Some(kept), Some(made)) => {
                    kept.image == made.image && keypoint(kept) == keypoint(made)
                }
                _ => false,
            };
            if !same_row {
                payload.drop_stale_bitmap();
            }
        }
    }
    EditableTrack {
        observations,
        stage,
        origin: fresh.origin,
        source: old.source.clone(),
        thresholds: old.thresholds.clone(),
        repaint: old.repaint.clone(),
    }
}

/// The points a commit created, named by the point edit's own content hash, or
/// `None` for a commit that replaced one.
///
/// A committed track that replaces a point takes an index the value already
/// held, so it is named by the base's hash like any other row; one that creates
/// a point is a row no base has, and there is nothing but the edit itself for
/// its identity to reach back to.
fn created_points(
    next: &EditedReconstruction,
    report: &bench::CommitReport,
) -> Option<crate::document::CreatedPoints> {
    if report.replaced.is_some() {
        return None;
    }
    let record = next.point(report.point)?.to_record();
    next.point_edit_hash(std::slice::from_ref(&record))
        .ok()
        .map(|hash| crate::document::CreatedPoints {
            hash,
            indexes: vec![report.point],
        })
}
