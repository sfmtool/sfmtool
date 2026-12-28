// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Track View's body: one track, drawn in one of two modes.
//!
//! See `specs/gui/track-view.md`. The body draws an `EditableTrack` with a
//! header, a toolbar, the threshold boxes and a table of its observations, in
//! one of two modes ([`BodyMode`]):
//!
//! - **Viewed**, while Track View's *Edit* box is clear: the viewed track
//!   ([`crate::bench::viewed`]), the selected point read as an editable track
//!   and held off every bench. Nothing about it can be changed. The header
//!   carries the point's own summary, the toolbar only where its evaluation
//!   stands, the boxes judge the readings by the session's read-only bars, and
//!   the *Keep* column is a *Verdict* column saying what those bars give each
//!   row.
//! - **Edited**, while the box is ticked: the focused item on the selected
//!   node's bench ([`crate::bench`]), with every step that acts on it.
//!
//! Every column, tile, crop and reading is drawn the same way in both modes,
//! so a committed point and its copy on the bench are read in one layout with
//! one set of numbers. The differences are branches on the mode.
//!
//! The body decides nothing. Each gesture lands in [`TrackBodyResponse`] and
//! the dock applies it through the `AppState` method that pushes the version,
//! or in Viewed mode moves the selection, for the reason every other panel's
//! response works that way: the panel holds `&AppState` while it draws, and a
//! step needs it mutably.
//!
//! Almost no state lives here. The bench is the node's, at its cursor, and the
//! viewed track and its bars are `AppState`'s, so what the panel owns is the
//! threshold boxes' values during a drag, the *Lock* box Image Detail reads a
//! dot drag by, the tiles it has rendered and their hover views, the header's
//! summary, and the judgement the boxes produce. These are cached against the
//! track's own `Arc` rather than recomputed per frame, because the judgement is
//! `verdicts_if_unpinned` run over a copy (and a copy of a track carries its
//! patch bitmap) and a tile is a warp of a photograph's mip pyramid.
//! The row selection is not the panel's: it is the bench's, in
//! `AppState::bench_rows`, and a row click in Edited mode reports through
//! [`TrackBodyResponse::pick_row`].

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use sfmtool_core::bench::{
    bar_checks, verdicts_if_unpinned, BarChecks, EditableTrack, Observation, Provenance, Stage,
    StageKind, Thresholds, Unmeasured, Verdict,
};
use sfmtool_core::camera::{PhotographReadError, TileKey, TiledPhotograph};
use sfmtool_core::patch::self_similarity::{
    PatchEllipse, SelfSimilarityEllipse, SelfSimilarityEllipseUnits,
};
use sfmtool_core::reconstruction::colour_model::ColourModel;
use sfmtool_core::{EditedReconstruction, Point3D, SfmrReconstruction};

use crate::bench::live::Evaluation;
use crate::bench::viewed::ViewedTrack;
use crate::bench::ViewOnlyStep;
use crate::click::RowClick;
use crate::normal_step::NormalStep;
use crate::save_patch::{
    SavePatchRequest, LOAD_PATCH_HINT, LOAD_PATCH_LABEL, SAVE_PATCH_HINT, SAVE_PATCH_LABEL,
    SAVE_TRACK_PATCH_HINT,
};
use crate::scene::{ImageRef, PointRef, ReconId, SceneNode};
use crate::state::{AppState, PeekedRead, PhotographSource, UNREADABLE_PHOTOGRAPH};
use crate::track_view::EDIT_LABEL;
use crate::widget_name::set_widget_name;

mod crop;
mod masked_plane_cells;
mod patch;
mod patch_surface;
mod reference;
mod surface_plot;
mod table;
mod term_picture;
mod tile;
mod zncc_hover;

#[cfg(test)]
mod tests;

pub(crate) use patch::track_patch_image;
pub(crate) use table::RowSummary;
#[cfg(any(test, feature = "mcp"))]
pub(crate) use tile::{patch_jacobian, render_surface};

/// Display size of the track's own patch, left of the toolbar.
const STORED_PATCH_SIZE: f32 = 64.0;

/// The accessible name of the header's patch surface slot.
const SURFACE_SLOT_NAME: &str = "Patch surface";

/// Which of the two ways the body draws a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BodyMode {
    /// The viewed track: the selected point, read-only. *Edit* is clear.
    Viewed,
    /// The focused item on the bench, with the steps that act on it. *Edit*
    /// is ticked.
    Edited,
}

/// What the body is drawing: the node, the mode, the track's label, and the
/// point the track was read from where that point is live at the cursor.
#[derive(Debug, Clone, PartialEq)]
struct Showing {
    node: ReconId,
    mode: BodyMode,
    label: String,
    /// The origin followed to the cursor, which is the viewed point itself in
    /// Viewed mode: what the crop's hover caption reads a feature index
    /// through.
    origin: Option<u32>,
}

/// The whole-track numbers the header prints beside the label: the error, the
/// track's length and the triangulation diagnostics, and for the viewed track
/// the point's own record, whose colour and homogeneous coordinates the header
/// shows.
#[derive(Debug, Clone, PartialEq)]
struct HeaderSummary {
    /// The point's stored record, for the viewed track only.
    point: Option<Point3D>,
    /// The reprojection error in pixels: the point's stored RMS error for the
    /// viewed track, the RMS of the kept rows' measured errors for a bench
    /// track. `None` where nothing has measured one.
    error_px: Option<f64>,
    /// How many observations the track keeps.
    track_length: usize,
    /// Whether the track is a direction rather than a place.
    at_infinity: bool,
    /// The largest angle between two observing rays, in degrees: `0` for a
    /// point at infinity or a single ray.
    max_angle_deg: f32,
    /// Inverse-depth z-score (`depth / σ_depth`); NaN when undefined.
    depth_z: f32,
    /// Condition number of the triangulation's normal matrix; NaN when
    /// undefined.
    condition: f32,
}

/// What a [`HeaderSummary`] was computed from: the mode, the node, the label,
/// the track (`None` for the viewed track, whose summary reads the point and
/// not the track) and the serial it was read at (the document serial for the
/// viewed track, the version serial for a bench one).
type SummaryKey = (BodyMode, ReconId, String, Option<HeldTrack>, u64);

/// The track one of the panel's caches was computed from, in that cache's key.
///
/// Two keys are equal when they hold the same `Arc`, and the key holds it
/// rather than its address: once the track a bare address named was dropped,
/// the allocator could put a new track at that address, and the cache would
/// read as current for a track it was never computed from.
#[derive(Clone)]
struct HeldTrack(Arc<EditableTrack>);

impl HeldTrack {
    fn of(track: &Arc<EditableTrack>) -> Self {
        Self(Arc::clone(track))
    }
}

impl PartialEq for HeldTrack {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// A click on a row of the Edited-mode table, G12's list: the row's
/// observation, which of G12's clicks it was, and the observations in the order
/// the rows were drawn, which a Shift-click's range runs along.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RowPick {
    /// The clicked row's observation.
    pub(crate) observation: usize,
    /// Which of G12's clicks it was.
    pub(crate) click: RowClick,
    /// Every row's observation, top to bottom, as the table drew them.
    pub(crate) shown: Vec<usize>,
}

/// What one frame of the body asks the dock to do.
///
/// Every field is one gesture, and at most one of them is set on a frame: the
/// entries that push a version are buttons and box releases, and each is
/// made once. In Viewed mode only the selection and hover fields,
/// `request_goto_point`, `viewed_thresholds` and the two patch-file actions
/// are ever set.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct TrackBodyResponse {
    /// The mode the body drew in, or `None` when it drew no track.
    pub(crate) mode: Option<BodyMode>,
    /// Viewed mode: a threshold box moved, carrying the read-only bars the
    /// boxes now stand at, for `AppState::set_viewed_thresholds`. Set on every
    /// frame of a drag, since the bars change nothing but what is drawn.
    pub(crate) viewed_thresholds: Option<Thresholds>,
    /// The toolbar's *Discard*.
    pub(crate) discard: Option<String>,
    /// *Rename* was committed: the item, and the label it should take.
    pub(crate) rename: Option<(String, String)>,
    /// *Fit*.
    pub(crate) fit: bool,
    /// *Grown Plane Normal* or *Masked Plane Normal*, carrying which.
    pub(crate) normal: Option<NormalStep>,
    /// *Normal With Settings...*: open the dialog of the normal steps' settings
    /// on the focused item.
    pub(crate) normal_with_settings: bool,
    /// The *Stage* toggle, carrying the stage it asks for.
    pub(crate) set_stage: Option<StageKind>,
    /// A threshold box was released, or a value typed into one was
    /// committed: the bars the seven boxes stand at, for the focused item.
    /// Set only when they differ from the track's own.
    pub(crate) apply_thresholds: Option<Thresholds>,
    /// A kept-at-seed row's *Accept walk*, carrying the observation: put its
    /// sighting where the last fit's walk would have taken it.
    pub(crate) accept_walk: Option<usize>,
    /// A track-stage row's *Set as reference*, carrying the observation: make
    /// it the track's reference and pin it.
    pub(crate) set_reference: Option<usize>,
    /// *Split off selected rows*, carrying the rows.
    pub(crate) split: Option<Vec<usize>>,
    /// An Edited-mode row was clicked. Applied through
    /// `AppState::pick_bench_observation`.
    pub(crate) pick_row: Option<RowPick>,
    /// *Duplicate*: put a copy of the focused item on the bench beside it.
    pub(crate) duplicate: bool,
    /// *Commit*.
    pub(crate) commit: bool,
    /// The *Surface Tiling Mode* box was cleared: end the sequence under way,
    /// if there is one (`AppState::stop_surface_tiling`).
    pub(crate) surface_tiling_off: bool,
    /// A row's menu opened on this frame, so that the dock looks for the index
    /// files its entries go by.
    pub(crate) row_menu_opened: bool,
    /// A row's *Build SIFT Files* (or the switch and the build), offered
    /// directly above the index build.
    pub(crate) build_sift_files: bool,
    /// A row's *Build Index Files* / *Rebuild Index Files*: the entry a row
    /// offers below the search when the workspace has no index of the node's
    /// images.
    pub(crate) build_index_files: bool,
    /// A row's *Find matches by SIFT query*, carrying the observation it was
    /// opened on.
    pub(crate) search_descriptors: Option<usize>,
    /// A track-stage row's *Find matches by geometry*, carrying the
    /// observation whose appearance is the explicit reference.
    pub(crate) search_geometry: Option<usize>,
    /// A row's *Keep* switch was clicked: the observation, and the verdict it
    /// switched to.
    pub(crate) set_verdict: Option<(usize, Verdict)>,
    /// Verdicts handed back to the thresholds in one step: a row's pin or
    /// its *Unpin, let the thresholds decide*, the row menu's unpin of a
    /// selection, or the *Keep* heading's pin, which names every pinned row.
    pub(crate) unpin_verdicts: Option<Vec<usize>>,
    /// Verdicts pinned as they stand in one step: the *Keep* heading's pin
    /// when no row is pinned, which names every row.
    pub(crate) pin_verdicts: Option<Vec<usize>>,
    /// The header's go-to button, or the empty state's *Go to Point...*: open
    /// the *Go to Point* dialog.
    pub(crate) request_goto_point: bool,
    /// *Save Patch...*: the point in Viewed mode, or the bench track with its
    /// current edits in Edited mode. The app asks for the path.
    pub(crate) save_patch: Option<SavePatchRequest>,
    /// *Load Patch...*: load a patch file into this reconstruction's bench.
    /// The app asks for the path.
    pub(crate) load_patch: Option<ReconId>,
    /// A row was clicked -- select this image.
    pub(crate) select_image: Option<usize>,
    /// Which of G1's clicks a Viewed-mode row's click was. An Edited-mode row
    /// is a row of G12's list, and its click is always `Select` here.
    pub(crate) click: crate::click::Click,
    /// A row was double-clicked -- enter camera view for this image.
    pub(crate) request_camera_view: Option<usize>,
    /// The clicked row's observation, in that image's own pixels: the place the
    /// Image Detail panel is asked to bring into view along with the image.
    /// `None` for an observation nothing has placed yet.
    pub(crate) reveal_feature: Option<[f32; 2]>,
    /// The image under the pointer, for cross-panel hover.
    pub(crate) hovered_image: Option<usize>,
    /// Whether the pointer is inside the panel.
    pub(crate) has_pointer: bool,
}

/// Track View's body state.
pub(crate) struct TrackBody {
    /// Where the threshold boxes stand.
    ///
    /// In Edited mode, the **focused item's own bars**, copied from it on
    /// every frame no box is being dragged, so an undo, a redo, a step over
    /// the wire or a change of focused item moves the boxes with it. Only
    /// during a drag does this hold a value the track does not: the drag
    /// repaints the table live, and its release applies the bars to the track
    /// as one version. The panel therefore never holds bars a *Fit* would not
    /// use.
    ///
    /// In Viewed mode, the session's read-only bars
    /// (`AppState::viewed_thresholds`), copied from the state every frame; a
    /// box that moves reports the new bars through
    /// [`TrackBodyResponse::viewed_thresholds`].
    thresholds: Thresholds,
    /// Whether a threshold box was being dragged on the last frame in Edited
    /// mode, which is what keeps [`TrackBody::thresholds`] from being reset to
    /// the track's bars in the middle of the drag.
    sliding: bool,
    /// What the boxes say about each observation of the track drawn, which is
    /// what its readings and its *Keep* or *Verdict* cell are coloured by:
    /// `None` for an observation nothing at the track's stage has measured,
    /// which the bars do not judge, and for the row holding the reference
    /// where unpinning it would move the bitmap ([`TrackBody::reference_waits`]).
    judged: Vec<Option<Judgement>>,
    /// The pinned row that holds the reference where unpinning it would render
    /// the bitmap again from the rule's pick, so the bars cannot judge it
    /// until that render: its [`TrackBody::judged`] entry is `None` although
    /// the row is measured. Computed with [`TrackBody::judged`].
    reference_waits: Option<usize>,
    /// The mode, the track's label, its `Arc` and the bars
    /// [`TrackBody::judged`] was computed from. A step on the track, or an
    /// evaluation of the viewed track landing, gives it a new `Arc`, which is
    /// what says the judgement is stale.
    judged_for: Option<(BodyMode, String, HeldTrack, Thresholds)>,
    /// Why the focused item cannot be committed, or `None` when it can, as of
    /// the value and the track [`TrackBody::commit_refusal_for`] last asked.
    ///
    /// Cached rather than asked per frame: the question is
    /// `sfmtool_core::bench::commit` itself, asked of the very track the button
    /// would commit so that the button and the step cannot disagree, and that
    /// builds a point record. It is stale exactly when the track's `Arc` or the
    /// node's version moves, which is what the key below holds.
    commit_refusal: Option<String>,
    /// The item, the track's `Arc` and the version [`TrackBody::commit_refusal`]
    /// was asked at.
    commit_refusal_for: Option<(String, HeldTrack, u64)>,
    /// What the panel last drew, which the row menus, the tiles and the crop
    /// captions are read against.
    showing: Option<Showing>,
    /// The header's summary, and what it was computed from. Computed once per
    /// key rather than per frame, because the triangulation diagnostics
    /// triangulate.
    summary: Option<(SummaryKey, Option<HeaderSummary>)>,
    /// A rename in progress: the item, and the text typed so far.
    renaming: Option<(String, String)>,
    /// The rendered tile of each observation, by observation index.
    ///
    /// Keyed by the row rather than by the image, because two observations can
    /// name one image and they are two pictures: at the cluster stage each has
    /// its own position and shape. A tile is a warp of a photograph's mip
    /// pyramid, so it is rendered once and kept; what says it is stale is
    /// [`TrackBody::tiles_for`].
    tiles: HashMap<usize, Option<egui::TextureHandle>>,
    /// The Jacobian at the centre of each observation's tile, by observation
    /// index, that the *Zoom* cell prints its zoom from and the *Zoom* column
    /// orders by ([`tile::patch_jacobian`]). Kept and dropped with
    /// [`TrackBody::tiles`], since it is the Jacobian of the warp the tile is
    /// drawn through, but filled without the photograph: a row whose photograph is
    /// still decoding, or cannot be read, has its numbers all the same, and
    /// they are the numbers `get_bench_track` reports. `None` is cached as the
    /// tile's is.
    jacobians: HashMap<usize, Option<patch::PatchJacobian>>,
    /// The track and the exact track value [`TrackBody::tiles`] was rendered
    /// from: the label, and the track's `Arc`. Any step on the track gives it
    /// a new `Arc`, and every step that moves a tile is one.
    tiles_for: Option<(String, HeldTrack)>,
    /// The hover view of each row's tile, by observation index: rendered the
    /// first time the pointer rests on that tile, and kept and dropped with
    /// [`TrackBody::tiles`], since it is the same picture made wider and goes
    /// stale exactly when the tile does. `None` is cached as the tile's is.
    contexts: HashMap<usize, Option<tile::DrawnContext>>,
    /// The crop of each row's photograph around the patch's outline, by
    /// observation index, kept and dropped with [`TrackBody::tiles`]: it moves
    /// exactly when the tile does. `None` is cached as the tile's is.
    crops: HashMap<usize, Option<crate::patch_pictures::crop::DrawnCrop>>,
    /// The hover view of each row's crop, rendered the first time the pointer
    /// rests on that crop and dropped with [`TrackBody::crops`].
    crop_contexts: HashMap<usize, Option<crate::patch_pictures::crop::DrawnCrop>>,
    /// Why a read of a row's photograph failed, by observation index, for the
    /// tile and crop cells to say in place of the picture they could not
    /// draw. Kept and dropped with [`TrackBody::tiles`], which caches the
    /// failed picture as `None`.
    read_failures: HashMap<usize, String>,
    /// The photograph tiles each picture not drawn yet needed when its render
    /// was last tried, by observation index and picture, which
    /// [`crate::state::read_peeked`] asks for together until all are there.
    /// Dropped for a picture once it is drawn, and with [`TrackBody::tiles`].
    needs: HashMap<(usize, Picture), Vec<TileKey>>,
    /// The rows whose photograph could not be read when a picture of theirs
    /// was last asked for. That answer is not kept: the next frame drops the
    /// pictures it left empty and asks again ([`TrackBody::retile_if_stale`]),
    /// so a row draws its pictures once its photograph can be read, whatever
    /// made it readable.
    unreadable: HashSet<usize>,
    /// The rows whose photograph is waiting for its mipmap
    /// ([`PeekedRead::Building`]) on this frame, whose tile and crop cells
    /// draw a spinner with [`crate::state::BUILDING_MIPMAP_LABEL`] in place
    /// of their pictures. Nothing is kept for such a picture, so each frame
    /// asks again, and this is made again on each frame.
    building: HashSet<usize>,
    /// The region pool the tiles, the crops and their hover views read their
    /// photographs through.
    regions: crate::patch_pictures::PanelRegionPool,
    /// The stored bitmap as blurred for each row's blur-matched score, by
    /// observation index, uploaded the first time the pointer rests on that
    /// row's *ZNCC* cell and dropped with [`TrackBody::tiles`], since a step
    /// that moves the track can change the bitmap and the blur. `None` is
    /// cached as the tile's is.
    blurred_bitmaps: HashMap<usize, Option<egui::TextureHandle>>,
    /// The stored bitmap as the *ZNCC* hover draws it beside the blurred one:
    /// at full brightness, unlike [`TrackBody::track_patch`], which dims a
    /// bitmap kept for judging. Uploaded the first time a hover asks for it
    /// and dropped with [`TrackBody::tiles`].
    hover_bitmap: Option<Option<egui::TextureHandle>>,
    /// The track's own patch drawn left of the toolbar, uploaded, or `None`
    /// until it has been asked for since the track moved. The inner `None` is
    /// a track with nothing to show, cached as the tile's is. Dropped with
    /// [`TrackBody::tiles`], since a step that moves the track gives it a new
    /// `Arc`.
    track_patch: Option<Option<egui::TextureHandle>>,
    /// The patch surface the header draws beside the track's patch, with its
    /// height picture uploaded, or `None` until it has been asked for since
    /// the track moved. The inner `None` is a track with no surface to show
    /// ([`patch_surface::shown_surface`]). Dropped with [`TrackBody::tiles`].
    surface: Option<Option<patch_surface::DrawnSurface>>,
    /// The measured patch surface the track-stage tiles and their hover views
    /// are rendered through ([`tile::render_surface`]), or `None` until it has
    /// been asked for since the track moved. The inner `None` is a track whose
    /// tiles are the flat square's. Built once per track rather than per row,
    /// since it carries the track's rows into its patch frame, and dropped
    /// with [`TrackBody::tiles`].
    render_surface: Option<Option<sfmtool_core::bench::RenderSurface>>,
    /// Each observation's visibility overlay, its view's visibility bits drawn
    /// over its tile, by observation index, uploaded the
    /// first time its row draws with *Visibility* ticked and dropped with
    /// [`TrackBody::tiles`].
    overlays: HashMap<usize, egui::TextureHandle>,
    /// Whether the *Visibility* box is ticked: each row's tile carries its
    /// visibility overlay. A tool setting for the reason [`TrackBody::lock`] is,
    /// on when the viewer starts.
    show_visibility: bool,
    /// What the last *Masked Plane Normal* of the drawn bench track read of
    /// its cells, while the track still has the patch frame that step left
    /// it at (`MaskedPlaneStates::cells_for_track`), as of this frame;
    /// `None` in Viewed mode. Asked every frame, since a step's worker
    /// replaces it.
    cells: Option<Arc<crate::bench::masked_plane_states::MaskedPlaneCells>>,
    /// The cells each row draws in its *Heights* cell and that cell's hover
    /// view, by observation index, built the first time the row draws.
    /// `None` is a row the cells have no positions for. Dropped with
    /// [`TrackBody::tiles`], and whenever [`TrackBody::cells`] changes.
    cell_marks: HashMap<usize, Option<Arc<masked_plane_cells::RowMarks>>>,
    /// Whether the *Colour Correction* box is ticked: each track-stage row of
    /// a calibrated image other than the reference's draws its tile and the
    /// tile's hover view in the reference photograph's colours, through its
    /// own photograph's colour record and the reference's
    /// ([`tile::corrected_image`]). A tool setting for the reason
    /// [`TrackBody::lock`] is, off when the viewer starts, and kept while the
    /// box is greyed.
    colour_correction: bool,
    /// Whether the *View Direction* box is ticked: with *Colour Correction* in
    /// effect and the track having a view-direction term, each tile that box
    /// draws in the reference photograph's colours is also brought to the
    /// brightness the term predicts from the reference's direction
    /// ([`term_picture::TermView::tile_gain`]). A tool setting as
    /// [`TrackBody::colour_correction`] is: off when the viewer starts, and
    /// kept while the box is greyed.
    view_direction: bool,
    /// Whether the line under the header shows the picture of the track's
    /// view-direction term. Closed when the viewer starts, and kept for the
    /// session and across tracks.
    term_open: bool,
    /// The view-direction term of the track drawn, with the node, the track
    /// and the version serial it was read at; `None` inside for a cluster.
    term: Option<((ReconId, HeldTrack, u64), Option<term_picture::TermView>)>,
    /// The disc of the picture of [`TrackBody::term`], uploaded the first
    /// time the picture is drawn and dropped with it.
    term_disc: Option<term_picture::DrawnDisc>,
    /// Each row's tile in the reference photograph's colours, by observation
    /// index and whether *View Direction* was in effect, for the rows of
    /// calibrated images other than the reference's, rendered the first time
    /// the row draws so. Both pictures of a row are kept, so that a click on
    /// *View Direction* partway through a frame draws no row with the other.
    /// Kept and dropped with [`TrackBody::tiles`], and also whenever the colour
    /// model, the reference or the view-direction term they were mapped
    /// through is not the one the node and the track hold
    /// ([`TrackBody::corrected_for`]). `None` is cached as the tile's is.
    corrected_tiles: HashMap<(usize, bool), Option<egui::TextureHandle>>,
    /// The hover view of each row's tile in the reference photograph's
    /// colours, keyed as [`TrackBody::corrected_tiles`] is, rendered the first
    /// time the pointer rests on the tile and dropped with [`TrackBody::corrected_tiles`].
    corrected_contexts: HashMap<(usize, bool), Option<tile::DrawnContext>>,
    /// The colour model, the reference observation and the view-direction term
    /// [`TrackBody::corrected_tiles`] and [`TrackBody::corrected_contexts`]
    /// were mapped through. The model is held rather than named by the
    /// version it came from, its records, vignetting curves and responses
    /// all compared, so a recalibration, a drop, an undo or a redo that
    /// changes any of them, a camera's response alone included, drops them
    /// and an edit that leaves the model as it was keeps them; a change of
    /// the track's reference, or of the term a commit of it would write, drops
    /// them too. `None` while neither holds a picture.
    corrected_for: Option<(ColourModel, Option<usize>, Option<[f32; 3]>)>,
    /// The self-similarity surface plot of each observation, by observation
    /// index, with the surface and tolerance it was drawn from. Checked
    /// against the row's own reading every frame and redrawn when that
    /// changes, since an evaluation replaces the readings without moving the
    /// tile.
    plots: HashMap<usize, (Vec<f64>, f64, Option<surface_plot::DrawnPlot>)>,
    /// What the table drew last frame, in row order.
    ///
    /// Recorded unconditionally rather than under `cfg(test)`, so that what the
    /// tests read is the very table the app draws.
    rows: Vec<RowSummary>,
    /// Why the selected node's SIFT index cannot be built, or `None` when it
    /// can, as of the node it was last asked about.
    ///
    /// Cached rather than asked per frame: the question stats `.sift` paths
    /// beside the workspace. It is asked again when a row's menu opens, which
    /// is where it is shown. The busy half of the
    /// refusal is asked every frame, in front of this, because that one is free
    /// and does move.
    build_refusal: Option<(ReconId, Option<String>)>,
    /// Where the drawn track's evaluation stood when this frame drew it:
    /// what the status at the head of the toolbar says, and how the rows print
    /// their numbers.
    evaluation: Evaluation,
    /// Whether a dot drag in Image Detail at the track stage moves the patch,
    /// every sighting following (`true`, the default), or that one sighting's
    /// keypoint alone (`false`). The *Lock* checkbox.
    ///
    /// A tool setting and not bench state: it says what the next gesture will
    /// mean rather than anything about the track, so toggling it is no step,
    /// pushes no version and is not undone by Undo. It lives here for the
    /// session and is not saved with the layout, because a lock left off by
    /// the last session would turn the next one's first drag into an edit of
    /// one sighting nobody asked for.
    ///
    /// Surface Tiling Mode holds it on: ticking the mode ticks it, and while
    /// the mode is on the box is greyed, so every drag of Image Detail's
    /// handles at the track stage is a move of the patch that the mode's
    /// sequence follows. Clearing the mode leaves it ticked.
    lock: bool,
    /// Whether Surface Tiling Mode is on: the *Surface Tiling Mode* box.
    /// *Duplicate* then also hands the copy's verdicts back to the thresholds
    /// and drops the observations they leave `out`, and a move of the patch by
    /// a handle of the 3D viewer or Image Detail runs Fit, Masked Plane
    /// Normal, Fit, Find matches by geometry, Masked Plane Normal, Fit and
    /// Commit
    /// ([`crate::bench::surface_tiling`]). A tool setting for the reason
    /// [`TrackBody::lock`] is: off when the viewer starts, kept for the
    /// session.
    surface_tiling: bool,
    /// Where the table's rows are scrolled to, both ways; the headings and the
    /// threshold row follow its sideways part. Kept to add a drag of the
    /// headings to.
    scroll_offset: egui::Vec2,
    /// The order the table's rows are drawn in, set by a click on a heading.
    /// A tool setting for the reason [`TrackBody::lock`] is, kept for the
    /// session and across tracks.
    sort: table::TableSort,
}

/// Which of a row's pictures a read of its photograph is for, so each keeps
/// the photograph tiles its render needs apart ([`TrackBody::needs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Picture {
    Tile,
    Context,
    Crop,
    CropContext,
    /// In the reference photograph's colours, and whether *View Direction*
    /// was in effect.
    CorrectedTile(bool),
    CorrectedContext(bool),
}

/// `render` of the photograph at `path`, run once every photograph tile it
/// needs is there, on a photograph made of exactly those tiles
/// ([`crate::state::read_peeked`]), the tiles it needed kept in `needs`
/// under `key` until it has run. `None` while the photograph's layout or
/// tiles are being read, which repaints when they land, and while its
/// mipmap is being made, which also puts the row in `building`; otherwise
/// the render's answer, or why it failed, or why the photograph cannot be
/// read, which also puts the row in `unreadable`.
#[allow(
    clippy::too_many_arguments,
    reason = "the panel's fields the read updates, each borrowed apart"
)]
fn read_picture<T>(
    needs: &mut HashMap<(usize, Picture), Vec<TileKey>>,
    unreadable: &mut HashSet<usize>,
    building: &mut HashSet<usize>,
    state: &AppState,
    path: &std::path::Path,
    key: (usize, Picture),
    ctx: &egui::Context,
    render: impl FnMut(&TiledPhotograph) -> Result<T, PhotographReadError>,
) -> Option<Result<T, String>> {
    let source = PhotographSource {
        cache: &state.photographs,
        requests: &state.photograph_requests,
        path,
    };
    let answer = match crate::state::read_peeked(source, needs.entry(key).or_default(), ctx, render)
    {
        PeekedRead::Loading => return None,
        PeekedRead::Building => {
            building.insert(key.0);
            return None;
        }
        PeekedRead::Unreadable => {
            unreadable.insert(key.0);
            Err(UNREADABLE_PHOTOGRAPH.to_string())
        }
        PeekedRead::Read(read) => read.map_err(|why| why.to_string()),
    };
    needs.remove(&key);
    Some(answer)
}

impl Default for TrackBody {
    fn default() -> Self {
        Self::new()
    }
}

impl TrackBody {
    pub(crate) fn new() -> Self {
        Self {
            thresholds: Thresholds::default(),
            sliding: false,
            judged: Vec::new(),
            reference_waits: None,
            judged_for: None,
            commit_refusal: None,
            commit_refusal_for: None,
            showing: None,
            summary: None,
            renaming: None,
            tiles: HashMap::new(),
            jacobians: HashMap::new(),
            tiles_for: None,
            contexts: HashMap::new(),
            crops: HashMap::new(),
            crop_contexts: HashMap::new(),
            read_failures: HashMap::new(),
            needs: HashMap::new(),
            unreadable: HashSet::new(),
            building: HashSet::new(),
            regions: crate::patch_pictures::PanelRegionPool::default(),
            blurred_bitmaps: HashMap::new(),
            hover_bitmap: None,
            track_patch: None,
            surface: None,
            render_surface: None,
            overlays: HashMap::new(),
            show_visibility: true,
            cells: None,
            cell_marks: HashMap::new(),
            colour_correction: false,
            view_direction: false,
            term_open: false,
            term: None,
            term_disc: None,
            corrected_tiles: HashMap::new(),
            corrected_contexts: HashMap::new(),
            corrected_for: None,
            plots: HashMap::new(),
            rows: Vec::new(),
            build_refusal: None,
            evaluation: Evaluation::Evaluating,
            lock: true,
            surface_tiling: false,
            scroll_offset: egui::Vec2::ZERO,
            sort: table::TableSort::default(),
        }
    }

    /// What the table drew last frame, in row order.
    #[cfg(test)]
    pub(crate) fn rows(&self) -> &[RowSummary] {
        &self.rows
    }

    /// Where the boxes stand.
    #[cfg(test)]
    pub(crate) fn thresholds(&self) -> &Thresholds {
        &self.thresholds
    }

    /// Where the drawn track's evaluation stood when the panel last drew it.
    #[cfg(test)]
    pub(crate) fn evaluation(&self) -> &Evaluation {
        &self.evaluation
    }

    /// The header's summary as the panel last drew it, or `None` when the
    /// track it drew has none (a cluster).
    #[cfg(test)]
    fn summary(&self) -> Option<&HeaderSummary> {
        self.summary
            .as_ref()
            .and_then(|(_, summary)| summary.as_ref())
    }

    /// Whether the *Lock* box is ticked: a track-stage dot drag in Image Detail
    /// moves the patch when it is, and one sighting's keypoint when it is not.
    ///
    /// The box's own state, whatever stage the focused item is in. At the
    /// cluster stage the box is greyed and every handle is already one
    /// sighting's, so what it holds there is only what the next track stage
    /// will be edited with.
    pub(crate) fn lock(&self) -> bool {
        self.lock
    }

    /// Whether the *Surface Tiling Mode* box is ticked.
    pub(crate) fn surface_tiling(&self) -> bool {
        self.surface_tiling
    }

    /// Tick or clear the *Surface Tiling Mode* box, for the tests that drive
    /// the mode without drawing a frame. Ticking it ticks *Lock*, as a click
    /// on the box does.
    #[cfg(test)]
    pub(crate) fn set_surface_tiling(&mut self, on: bool) {
        self.surface_tiling = on;
        if on {
            self.lock = true;
        }
    }

    /// Drop everything cached for a reconstruction that has left the scene.
    pub(crate) fn forget_recon(&mut self, id: ReconId) {
        self.tiles.clear();
        self.jacobians.clear();
        self.tiles_for = None;
        self.contexts.clear();
        self.crops.clear();
        self.crop_contexts.clear();
        self.read_failures.clear();
        self.needs.clear();
        self.unreadable.clear();
        self.building.clear();
        self.blurred_bitmaps.clear();
        self.hover_bitmap = None;
        self.track_patch = None;
        self.surface = None;
        self.render_surface = None;
        self.overlays.clear();
        self.cells = None;
        self.cell_marks.clear();
        self.corrected_tiles.clear();
        self.corrected_contexts.clear();
        self.corrected_for = None;
        self.term = None;
        self.term_disc = None;
        if self
            .showing
            .as_ref()
            .is_some_and(|showing| showing.node == id)
        {
            self.showing = None;
        }
        self.summary = None;
        self.judged_for = None;
        self.commit_refusal_for = None;
        self.build_refusal = None;
        self.sliding = false;
        self.judged.clear();
        self.reference_waits = None;
        self.rows.clear();
    }

    /// Forget what the last frame drew, for a frame that draws no track.
    pub(crate) fn draw_nothing(&mut self) {
        self.rows.clear();
        self.showing = None;
    }

    /// Draw the track Track View shows and report what the user did with it:
    /// the focused item in Edited mode when one is focused on the selected
    /// node, and otherwise the viewed track in Viewed mode. With neither, or
    /// with no node selected, it draws nothing and forgets the rows it drew.
    pub(crate) fn show(&mut self, ui: &mut egui::Ui, state: &AppState) -> TrackBodyResponse {
        let mut response = TrackBodyResponse::default();
        let panel_rect = ui.available_rect_before_wrap();
        if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
            response.has_pointer = panel_rect.contains(pos);
        }

        let Some(node) = crate::scene::selected_node(&state.scene, state.selected_recon) else {
            self.draw_nothing();
            return response;
        };
        let id = node.id;
        if let Some(label) = state.focused_track_label(id).map(str::to_string) {
            let track = Arc::clone(
                node.history
                    .current_bench()
                    .track(&label)
                    .expect("the focused label names a track"),
            );
            response.mode = Some(BodyMode::Edited);
            self.show_edited(ui, state, node, &label, &track, &mut response);
        } else if let Some(viewed) = state.viewed_track().filter(|viewed| viewed.node == id) {
            response.mode = Some(BodyMode::Viewed);
            self.show_viewed(ui, state, node, viewed, &mut response);
        } else {
            self.draw_nothing();
        }
        response
    }

    /// What both modes do before drawing: record what is shown, and bring the
    /// judgement and the tiles up to the track.
    fn enter(&mut self, showing: Showing, track: &Arc<EditableTrack>, evaluation: Evaluation) {
        let (mode, label) = (showing.mode, showing.label.clone());
        self.showing = Some(showing);
        self.evaluation = evaluation;
        self.rejudge_if_stale(mode, &label, track);
        self.retile_if_stale(&label, track);
    }

    /// Edited mode: the focused item, its steps, and its bars.
    fn show_edited(
        &mut self,
        ui: &mut egui::Ui,
        state: &AppState,
        node: &SceneNode,
        label: &str,
        track: &Arc<EditableTrack>,
        response: &mut TrackBodyResponse,
    ) {
        let id = node.id;
        self.reseat_thresholds(track);
        // The ID of the point the track was read from, where that point is
        // still in the version at the cursor: what the header's copy button
        // copies, and what the *Go to Point* dialog takes back.
        let origin = state.resolved_origin(node, track);
        self.enter(
            Showing {
                node: id,
                mode: BodyMode::Edited,
                label: label.to_string(),
                origin,
            },
            track,
            state
                .bench_evaluation(id, label)
                .unwrap_or(Evaluation::Evaluating),
        );
        self.reread_term_if_stale(node, track);
        self.recolour_if_stale(node.recon(), track);
        self.recell_if_stale(state.masked_plane_states.cells_for_track(id, label, track));
        self.recheck_commit_if_stale(label, track, node);

        // Why an index cannot be built beside this node, cached against the
        // node: every row's menu asks it, and the question stats files.
        if self.build_refusal.as_ref().map(|(of, _)| *of) != Some(id) {
            self.build_refusal = Some((id, state.sift_sources_refusal(id)));
        }

        let key: SummaryKey = (
            BodyMode::Edited,
            id,
            label.to_string(),
            Some(HeldTrack::of(track)),
            node.history.current_version().serial.as_u64(),
        );
        if self.summary.as_ref().map(|(of, _)| of) != Some(&key) {
            self.summary = Some((key, track_summary(node.recon(), track)));
        }
        let summary = self.summary.as_ref().and_then(|(_, s)| s.clone());

        let point_id = origin.map(|index| crate::scene::point_id(node, index as usize));
        response.request_goto_point =
            show_header(ui, label, track, point_id.as_deref(), summary.as_ref());
        self.show_term(ui, node, state, track, response);
        // The track's own patch at the left, under the title, and the stage's
        // line, the toolbar and the boxes beside it, so the table's separator
        // runs straight under the patch.
        let patch = self.ensure_track_patch(ui.ctx(), label, track);
        // Greyed while the node is busy or its bench is view-only, with that
        // sentence: a release there would be refused, and a box that snapped
        // back after a drag would say less than one that could not be dragged.
        let busy = state.bench_edit_refusal(id, ViewOnlyStep::Track);
        let hover = match &busy {
            Some(why) => BoxHover::Refused(why),
            None => BoxHover::Tip(EDITED_BARS_TIP),
        };
        let mut moved = BoxesMoved::default();
        ui.horizontal_top(|ui| {
            let kind = patch::BitmapKind::of(track);
            self.show_patch_column(ui, node.recon(), track, patch, BodyMode::Edited, kind);
            self.show_surface_slot(ui, node.recon(), track);
            ui.vertical(|ui| {
                show_headline(ui, track);
                self.show_toolbar(ui, state, node, label, track, response);
                moved = geometry_search_boxes(ui, &mut self.thresholds, hover);
            });
        });
        ui.separator();
        moved.merge(self.show_table(ui, node.recon(), id, state, track, hover, response));
        if response.row_menu_opened {
            // Asked again on the next frame, which lays the menu out.
            self.build_refusal = None;
        }
        // A release applies what the drag left the boxes at. Painted by this
        // frame's value from the next frame on, which is the frame the dock
        // has applied it by.
        response.apply_thresholds = self.bars_to_apply(moved, track);
    }

    /// Viewed mode: the viewed track, read-only, with the point's own summary
    /// and the read-only bars.
    fn show_viewed(
        &mut self,
        ui: &mut egui::Ui,
        state: &AppState,
        node: &SceneNode,
        viewed: &ViewedTrack,
        response: &mut TrackBodyResponse,
    ) {
        let id = node.id;
        let track = &viewed.track;
        // The session's bars, every frame: the dock applies what a box
        // reports at the end of the frame, so the next frame reads it back.
        self.thresholds = state.viewed_thresholds.clone();
        self.sliding = false;
        self.enter(
            Showing {
                node: id,
                mode: BodyMode::Viewed,
                label: viewed.label.clone(),
                origin: Some(viewed.point),
            },
            track,
            viewed.evaluation.clone(),
        );
        self.reread_term_if_stale(node, track);
        self.recolour_if_stale(node.recon(), track);
        // A committed point has no cells: they are kept for a bench track.
        self.recell_if_stale(None);

        let key: SummaryKey = (
            BodyMode::Viewed,
            id,
            viewed.label.clone(),
            None,
            viewed.document.as_u64(),
        );
        if self.summary.as_ref().map(|(of, _)| of) != Some(&key) {
            self.summary = Some((key, point_summary(node.edited(), viewed.point)));
        }
        let summary = self.summary.as_ref().and_then(|(_, s)| s.clone());

        // Minted every frame rather than kept from the build: an edit or an
        // undo can change which content the earliest rule mints against
        // without moving the selection, and the header must show the ID that
        // resolves now.
        let point_id = crate::scene::point_id(node, viewed.point as usize);
        response.request_goto_point = show_viewed_header(ui, &point_id, summary.as_ref());
        self.show_term(ui, node, state, track, response);
        let on_bench = state.bench_item_from_point(PointRef::new(id, viewed.point as usize));
        let patch = self.ensure_track_patch(ui.ctx(), &viewed.label, track);
        ui.horizontal_top(|ui| {
            let kind = patch::BitmapKind::Patch;
            self.show_patch_column(ui, node.recon(), track, patch, BodyMode::Viewed, kind);
            self.show_surface_slot(ui, node.recon(), track);
            ui.vertical(|ui| {
                ui.weak(bench_line(on_bench.as_deref()));
                ui.horizontal_wrapped(|ui| {
                    show_evaluation(ui, &self.evaluation);
                    let save_refusal =
                        crate::save_patch::save_patch_refusal(node.edited(), viewed.point);
                    if entry(ui, SAVE_PATCH_LABEL, save_refusal, SAVE_PATCH_HINT) {
                        response.save_patch = Some(SavePatchRequest::Point(PointRef::new(
                            id,
                            viewed.point as usize,
                        )));
                    }
                    if entry(
                        ui,
                        LOAD_PATCH_LABEL,
                        state.load_patch_refusal(id),
                        LOAD_PATCH_HINT,
                    ) {
                        response.load_patch = Some(id);
                    }
                });
                geometry_search_boxes(ui, &mut self.thresholds, BoxHover::Tip(VIEWED_BARS_TIP));
            });
        });
        ui.separator();
        let hover = BoxHover::Tip(VIEWED_BARS_TIP);
        self.show_table(ui, node.recon(), id, state, track, hover, response);
        // The boxes in Viewed mode hold the session's read-only bars, and are
        // never greyed: a drag or a typed value recolours the readings and the
        // *Verdict* column and changes nothing else. Any frame a box moved
        // them hands the new bars to the dock, for
        // `AppState::set_viewed_thresholds`.
        response.viewed_thresholds =
            (self.thresholds != state.viewed_thresholds).then(|| self.thresholds.clone());
    }

    /// The mode the body last drew in, or `None` when it drew no track.
    fn mode(&self) -> Option<BodyMode> {
        self.showing.as_ref().map(|showing| showing.mode)
    }

    /// The toolbar: every step that acts on the focused item, each greyed with
    /// the sentence naming what is missing.
    fn show_toolbar(
        &mut self,
        ui: &mut egui::Ui,
        state: &AppState,
        node: &SceneNode,
        label: &str,
        track: &EditableTrack,
        response: &mut TrackBodyResponse,
    ) {
        let id = node.id;
        // Every step here edits the track, and is greyed by the busy node or
        // a view-only bench; Discard and Rename are not edits of the track and
        // are greyed by the busy node alone.
        let busy = state.bench_edit_refusal(id, ViewOnlyStep::Track);
        let housekeeping = state.busy_refusal(id);
        ui.horizontal_wrapped(|ui| {
            // The arrow is U+2192, which the proportional family draws from
            // its Hack fallback (`fonts.rs`).
            let (next, stage_label) = match track.stage_kind() {
                StageKind::Cluster => (StageKind::Track, "Stage: cluster \u{2192} track"),
                StageKind::Track => (StageKind::Cluster, "Stage: track \u{2192} cluster"),
            };
            let refusals = photometric_refusals(busy.as_deref(), track, next);
            show_evaluation(ui, &self.evaluation);
            if entry(
                ui,
                "Fit",
                refusals.fit,
                "Localize every sighting against the patch, re-triangulate the \
                 in ones and render the bitmap again: this one moves the track",
            ) {
                response.fit = true;
            }
            if entry(
                ui,
                GROWN_PLANE_NORMAL_LABEL,
                refusals.normal.clone(),
                "Fit one plane to the photographs, growing a window from each \
                 picked view's keypoint out to the whole patch, and turn the patch \
                 to it, keeping its centre and every keypoint. It trusts the \
                 keypoints: Fit first where they may be off, and after it to \
                 relocalize them on the turned patch",
            ) {
                response.normal = Some(NormalStep::grown_plane());
            }
            if entry(
                ui,
                MASKED_PLANE_NORMAL_LABEL,
                refusals.normal.clone(),
                "Run Grown Plane Normal, then fit a plane to only the cells of a square \
                 three patch widths across around the point that lie on that plane, and \
                 turn the patch to it, keeping its centre and every keypoint. A second \
                 press on the same track starts from the cells the first one kept and \
                 skips Grown Plane Normal",
            ) {
                response.normal = Some(NormalStep::masked_plane());
            }
            if entry(
                ui,
                NORMAL_WITH_SETTINGS_LABEL,
                refusals.normal.clone(),
                "Choose one of the two normal steps, with what each is good for, change \
                 its settings and run it on this track",
            ) {
                response.normal_with_settings = true;
            }
            if entry(
                ui,
                stage_label,
                refusals.stage,
                "Move the track between its two representations",
            ) {
                response.set_stage = Some(next);
            }
            let selected = state.selected_bench_observations(id, label);
            let split_refusal = busy.clone().or_else(|| split_refusal(selected, track));
            if entry(
                ui,
                &split_entry_text(selected.len()),
                split_refusal,
                "Move the selected rows onto a second track beside this one",
            ) {
                response.split = Some(selected.to_vec());
            }
            let duplicate_refusal = busy.clone().or_else(|| state.duplicate_refusal(id, label));
            if entry(
                ui,
                "Duplicate",
                duplicate_refusal,
                "Put a copy of this track on the bench and work on that: a patch \
                 already fitted to one piece of surface is most of the way to the \
                 piece beside it (Ctrl+D)",
            ) {
                response.duplicate = true;
            }
            let commit_refusal = busy.clone().or_else(|| self.commit_refusal.clone());
            if entry(
                ui,
                "Commit",
                commit_refusal,
                "Write the track into the reconstruction",
            ) {
                response.commit = true;
            }
            if entry(
                ui,
                "Discard",
                housekeeping.clone(),
                "Take this track off the bench",
            ) {
                response.discard = Some(label.to_string());
            }
            let save_refusal = crate::save_patch::track_patch_refusal(node.edited(), track);
            if entry(ui, SAVE_PATCH_LABEL, save_refusal, SAVE_TRACK_PATCH_HINT) {
                response.save_patch = Some(SavePatchRequest::Track {
                    recon: id,
                    label: label.to_string(),
                });
            }
            if entry(
                ui,
                LOAD_PATCH_LABEL,
                state.load_patch_refusal(id),
                LOAD_PATCH_HINT,
            ) {
                response.load_patch = Some(id);
            }
        });
        ui.horizontal_wrapped(|ui| {
            self.show_lock(ui, track);
            self.show_surface_tiling(ui, state, id, label, response);
            self.show_rename(ui, label, housekeeping, response);
        });
    }

    /// The *Lock* box: whether dragging a sighting's dot in Image Detail moves
    /// the patch or that sighting alone.
    ///
    /// Never greyed by a busy node, because toggling it is no step: it changes
    /// what the next drag will mean, and a drag on a busy node is refused on
    /// its own. Greyed at the cluster stage instead, where there is nothing
    /// for it to decide: a cluster has no shared geometry, so every handle is
    /// already one sighting's own. Greyed and ticked while Surface Tiling Mode
    /// is on, which holds it on ([`TrackBody::lock`]).
    fn show_lock(&mut self, ui: &mut egui::Ui, track: &EditableTrack) {
        if self.surface_tiling {
            // Ticked when the mode was, and greyed since: the box cannot be
            // cleared while the mode holds it.
            self.lock = true;
            ui.add_enabled(false, egui::Checkbox::new(&mut self.lock, LOCK_LABEL))
                .on_disabled_hover_text(LOCK_HELD_BY_SURFACE_TILING);
            return;
        }
        let at_cluster = track.stage_kind() == StageKind::Cluster;
        let checkbox = ui.add_enabled(!at_cluster, egui::Checkbox::new(&mut self.lock, LOCK_LABEL));
        if at_cluster {
            checkbox.on_disabled_hover_text(LOCK_AT_CLUSTER);
        } else if self.lock {
            checkbox.on_hover_text(
                "Locked: dragging a sighting's dot in Image Detail slides the patch, and \
                every sighting follows it. Clear to move one keypoint on its own",
            );
        } else {
            checkbox.on_hover_text(
                "Unlocked: dragging a sighting's dot in Image Detail moves that keypoint \
                alone, and the patch and every other sighting stay where they are. The \
                outline's edges and corners, the normal's segment and arrowhead, and the \
                ghost outline in an image the track has no sighting in take no drag \
                while unlocked, a sighting having no size, turn, depth or facing of its \
                own and the ghost no keypoint to move",
            );
        }
    }

    /// The *Surface Tiling Mode* box, and after it the step a sequence under
    /// way on this item is at.
    ///
    /// Never greyed, for the reason *Lock* is not: toggling it is no step,
    /// and each step the mode takes is refused on its own. Ticking it ticks
    /// *Lock*, which it then holds on; clearing it leaves *Lock* ticked and
    /// ends a sequence under way.
    fn show_surface_tiling(
        &mut self,
        ui: &mut egui::Ui,
        state: &AppState,
        id: ReconId,
        label: &str,
        response: &mut TrackBodyResponse,
    ) {
        use crate::bench::surface_tiling::SURFACE_TILING_LABEL;
        let checkbox = ui
            .checkbox(&mut self.surface_tiling, SURFACE_TILING_LABEL)
            .on_hover_text(
                "Tile a surface with patches. Duplicate (Ctrl+D) also hands the copy's \
                 verdicts back to the thresholds and drops the observations they leave \
                 out; each move, turn or resize of the patch with the handles of the 3D \
                 viewer or Image Detail then runs Fit, Masked Plane Normal, Fit, Find \
                 matches by geometry, Masked Plane Normal, Fit and Commit",
            );
        if checkbox.changed() {
            if self.surface_tiling {
                self.lock = true;
            } else {
                response.surface_tiling_off = true;
            }
        }
        if let Some(status) = state.surface_tiling_status(id, label) {
            ui.spinner();
            ui.label(status);
        }
    }

    /// *Rename*, which opens a field in place and commits on Enter.
    fn show_rename(
        &mut self,
        ui: &mut egui::Ui,
        label: &str,
        busy: Option<String>,
        response: &mut TrackBodyResponse,
    ) {
        match self.renaming.as_mut() {
            None => {
                if entry(ui, "Rename", busy, "Give this item a name of your own") {
                    self.renaming = Some((label.to_string(), label.to_string()));
                }
            }
            Some((item, text)) => {
                let item = item.clone();
                let field = ui.add(egui::TextEdit::singleline(text).desired_width(140.0));
                // Named for what it holds, since the Rename button it replaces
                // is gone while it is open.
                set_widget_name(&field, RENAME_NAME);
                let commit = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let typed = text.clone();
                if commit || ui.button("Set").clicked() {
                    response.rename = Some((item, typed));
                    self.renaming = None;
                } else if ui.button("Cancel").clicked() {
                    self.renaming = None;
                }
            }
        }
    }

    /// The bars to apply after the boxes moved as `moved` on this frame, in
    /// Edited mode: a drag paints the table live, and its release (or a typed
    /// value's commit) hands back the bars to apply as one version. `None` on
    /// every other frame, and on a release that left the bars where the track
    /// has them.
    fn bars_to_apply(&mut self, moved: BoxesMoved, track: &EditableTrack) -> Option<Thresholds> {
        self.sliding = moved.sliding;
        (moved.released && !moved.sliding && self.thresholds != track.thresholds)
            .then(|| self.thresholds.clone())
    }

    /// Put the boxes where the focused item's own bars are, unless a box
    /// is being dragged.
    ///
    /// Every frame, rather than when something is seen to change: the boxes
    /// show the track's bars and nothing else, so whatever moved them -- a
    /// box's release here, `apply_bench_track_thresholds` over the wire, an
    /// undo or redo of either, another item focused -- the boxes follow.
    fn reseat_thresholds(&mut self, track: &EditableTrack) {
        if !self.sliding || self.mode() != Some(BodyMode::Edited) {
            self.thresholds = track.thresholds.clone();
            self.sliding = false;
        }
    }

    /// Recompute the judgement when the track or the bars have moved.
    ///
    /// Both halves are the core's own: the readings are judged by
    /// `bar_checks`, and the proposal is `verdicts_if_unpinned`, which gives an
    /// unpinned row what applying the bars would do -- the same core step a
    /// box's release applies, so a row can never be shown one way and turned
    /// another when the box is let go -- and a pinned row what unpinning it
    /// would. Both run with the boxes' bars, so they follow a drag live. The
    /// viewed track's rows are all pinned, so its proposals are exactly the
    /// verdicts its *Verdict* column shows: what the bench's own evaluation
    /// would give each row once the point is on the bench and unpinned.
    fn rejudge_if_stale(&mut self, mode: BodyMode, label: &str, track: &Arc<EditableTrack>) {
        let key = (
            mode,
            label.to_string(),
            HeldTrack::of(track),
            self.thresholds.clone(),
        );
        if self.judged_for.as_ref() == Some(&key) {
            return;
        }
        let mut with_bars = (**track).clone();
        with_bars.thresholds = self.thresholds.clone();
        let stage = track.stage_kind();
        let proposals = verdicts_if_unpinned(&with_bars);
        self.reference_waits = with_bars.held_reference().filter(|&r| {
            proposals.get(r).is_some_and(|p| p.is_none())
                && bar_checks(&with_bars.observations[r], stage, &self.thresholds).is_some()
        });
        self.judged = proposals
            .into_iter()
            .zip(&with_bars.observations)
            .map(|(proposal, observation)| {
                Some(Judgement {
                    checks: bar_checks(observation, stage, &self.thresholds)?,
                    proposal: proposal?,
                    grazing: stage == StageKind::Track
                        && matches!(
                            observation.track.as_ref().and_then(|m| m.reason),
                            Some(Unmeasured::Grazing { .. })
                        ),
                })
            })
            .collect();
        self.judged_for = Some(key);
    }

    /// Ask again why the focused item cannot be committed, when the track or the
    /// node's version has moved since the last time.
    ///
    /// The question is the core commit itself, asked of the very track the
    /// button would commit, so the button and the step cannot disagree about
    /// when it can run; asking it per frame would build a point record per
    /// frame, and the answer changes only when one of the two things it is a
    /// function of does.
    fn recheck_commit_if_stale(
        &mut self,
        label: &str,
        track: &std::sync::Arc<EditableTrack>,
        node: &SceneNode,
    ) {
        let key = (
            label.to_string(),
            HeldTrack::of(track),
            node.history.current_version().serial.as_u64(),
        );
        if self.commit_refusal_for.as_ref() == Some(&key) {
            return;
        }
        self.commit_refusal = sfmtool_core::bench::commit(node.edited(), track)
            .err()
            .map(|why| why.to_string());
        self.commit_refusal_for = Some(key);
    }

    /// The tile one row draws, rendering it if this is the first frame that has
    /// asked for it since the track moved.
    ///
    /// `None` from the render is a real answer and is cached as one: an
    /// observation with no patch behind it yet has no tile, and re-attempting
    /// the warp every frame would be the cost the cache exists to avoid. A
    /// tile whose photograph tiles are not all there yet is not cached as a
    /// miss: they are being read off the GUI thread, which repaints when
    /// they land, and the next frame's look finds them
    /// ([`crate::state::read_peeked`]). A read of the photograph that fails,
    /// or a photograph that cannot be read, is cached as `None`, with why in
    /// [`TrackBody::read_failures`].
    fn ensure_tile(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
        state: &AppState,
    ) -> Option<egui::TextureId> {
        if let Some(cached) = self.tiles.get(&observation) {
            return cached.as_ref().map(|texture| texture.id());
        }
        let (image, path) = self.photograph(recon, track, observation)?;
        let surface = self
            .render_surface
            .get_or_insert_with(|| tile::render_surface(recon, track))
            .as_ref();
        let pool = self.regions.pool();
        let tile = read_picture(
            &mut self.needs,
            &mut self.unreadable,
            &mut self.building,
            state,
            &path,
            (observation, Picture::Tile),
            ctx,
            |src| {
                tile::render(
                    ctx,
                    recon,
                    track,
                    observation,
                    surface,
                    src,
                    pool,
                    format!("bench_tile_{}_{observation}", image.index()),
                )
            },
        )?;
        let tile = self.unless_failed(observation, tile);
        let texture_id = tile.as_ref().map(|texture| texture.id());
        self.tiles.insert(observation, tile);
        texture_id
    }

    /// The picture the *Patch* cell draws for one row, and how it is
    /// coloured: with *Colour Correction* in effect
    /// ([`TrackBody::correction_reference`]), the reference's own row as
    /// rendered, another row's tile in the reference photograph's colours
    /// where its image is calibrated ([`TrackBody::ensure_corrected_tile`]),
    /// and its tile as rendered, marked, where it is not; otherwise its tile
    /// as rendered ([`TrackBody::ensure_tile`]).
    fn ensure_shown_tile(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
        state: &AppState,
    ) -> (Option<egui::TextureId>, TileColour) {
        let Some(reference) = self.correction_reference(recon, track) else {
            let tile = self.ensure_tile(ctx, recon, track, observation, state);
            return (tile, TileColour::AsRendered);
        };
        if observation == reference.observation {
            let tile = self.ensure_tile(ctx, recon, track, observation, state);
            return (tile, TileColour::Reference);
        }
        match row_correction(recon, track, observation, reference, self.term_in_effect()) {
            Some(correction) => (
                self.ensure_corrected_tile(ctx, recon, track, observation, state, &correction),
                match correction.light_gain {
                    Some(_) => TileColour::CorrectedToReferenceDirection,
                    None => TileColour::Corrected,
                },
            ),
            None => (
                self.ensure_tile(ctx, recon, track, observation, state),
                TileColour::NotCalibrated,
            ),
        }
    }

    /// One row's tile in the reference photograph's colours through
    /// `correction` ([`tile::corrected_image`]), rendering it if this is the
    /// first frame that has asked for it since the track, the colour model or
    /// the reference moved. Cached as [`Self::ensure_tile`] caches the tile as
    /// rendered.
    fn ensure_corrected_tile(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
        state: &AppState,
        correction: &tile::Correction<'_>,
    ) -> Option<egui::TextureId> {
        let key = (observation, correction.light_gain.is_some());
        if let Some(cached) = self.corrected_tiles.get(&key) {
            return cached.as_ref().map(|texture| texture.id());
        }
        let (image, path) = self.photograph(recon, track, observation)?;
        let surface = self
            .render_surface
            .get_or_insert_with(|| tile::render_surface(recon, track))
            .as_ref();
        let pool = self.regions.pool();
        let tile = read_picture(
            &mut self.needs,
            &mut self.unreadable,
            &mut self.building,
            state,
            &path,
            (observation, Picture::CorrectedTile(key.1)),
            ctx,
            |src| {
                let picture = tile::corrected_image(
                    recon,
                    track,
                    observation,
                    surface,
                    src,
                    pool,
                    correction,
                )?;
                Ok(picture.map(|picture| {
                    ctx.load_texture(
                        format!("bench_corrected_tile_{}_{observation}", image.index()),
                        picture,
                        egui::TextureOptions::NEAREST,
                    )
                }))
            },
        )?;
        let tile = self.unless_failed(observation, tile);
        let texture_id = tile.as_ref().map(|texture| texture.id());
        self.note_mapped_through(recon, track);
        self.corrected_tiles.insert(key, tile);
        texture_id
    }

    /// The hover view of one row's tile in the reference photograph's colours
    /// through `correction` ([`tile::corrected_context`]), rendering it if
    /// this is the first frame that has asked for it since the track, the
    /// colour model or the reference moved, as [`Self::ensure_context`]
    /// renders the hover view as rendered.
    fn ensure_corrected_context(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
        state: &AppState,
        correction: &tile::Correction<'_>,
    ) -> Option<&tile::DrawnContext> {
        let key = (observation, correction.light_gain.is_some());
        if !self.corrected_contexts.contains_key(&key) {
            let (image, path) = self.photograph(recon, track, observation)?;
            let surface = self
                .render_surface
                .get_or_insert_with(|| tile::render_surface(recon, track))
                .as_ref();
            let pool = self.regions.pool();
            let context = read_picture(
                &mut self.needs,
                &mut self.unreadable,
                &mut self.building,
                state,
                &path,
                (observation, Picture::CorrectedContext(key.1)),
                ctx,
                |src| {
                    tile::corrected_context(
                        recon,
                        track,
                        observation,
                        surface,
                        src,
                        pool,
                        correction,
                    )
                },
            )?;
            let drawn = self.unless_failed(observation, context).map(|context| {
                tile::DrawnContext::new(
                    ctx,
                    context,
                    format!(
                        "bench_corrected_tile_context_{}_{observation}",
                        image.index()
                    ),
                )
            });
            self.note_mapped_through(recon, track);
            self.corrected_contexts.insert(key, drawn);
        }
        self.corrected_contexts.get(&key).and_then(Option::as_ref)
    }

    /// Whether the hover view of a row's tile drawn as `colour` has been
    /// asked for since the track, the colour model or the reference moved,
    /// whatever it held.
    fn context_asked(&self, observation: usize, colour: TileColour) -> bool {
        match colour {
            TileColour::Corrected | TileColour::CorrectedToReferenceDirection => {
                let through_term = colour == TileColour::CorrectedToReferenceDirection;
                self.corrected_contexts
                    .contains_key(&(observation, through_term))
            }
            TileColour::AsRendered | TileColour::Reference | TileColour::NotCalibrated => {
                self.contexts.contains_key(&observation)
            }
        }
    }

    /// The reference photograph the rows are drawn in the colours of, where
    /// *Colour Correction* changes what the rows draw: the box is ticked and
    /// not greyed ([`colour_correction_refusal`]). `None` otherwise.
    fn correction_reference<'a>(
        &self,
        recon: &'a SfmrReconstruction,
        track: &'a EditableTrack,
    ) -> Option<tile::ReferenceColour<'a>> {
        if !self.colour_correction {
            return None;
        }
        colour_correction_reference(recon, track).ok()
    }

    /// The view-direction term the rows' tiles are drawn through while
    /// *Colour Correction* is in effect: that of the track drawn, where *View
    /// Direction* is ticked and it has one.
    fn term_in_effect(&self) -> Option<&term_picture::TermView> {
        let view = self.term_view().filter(|_| self.view_direction)?;
        view.term.is_some().then_some(view)
    }

    /// The view-direction term of the track drawn, as last read, or `None` at
    /// the cluster stage.
    fn term_view(&self) -> Option<&term_picture::TermView> {
        self.term.as_ref()?.1.as_ref()
    }

    /// Read the view-direction term of `track`, a track of `node`, again
    /// where the track or the version is not the one it was last read at.
    fn reread_term_if_stale(&mut self, node: &SceneNode, track: &Arc<EditableTrack>) {
        let version = node.history.current_version().serial.as_u64();
        let key = (node.id, HeldTrack::of(track), version);
        if self.term.as_ref().map(|(of, _)| of) != Some(&key) {
            let view = term_picture::TermView::of(node.edited(), track);
            self.term = Some((key, view));
            self.term_disc = None;
        }
    }

    /// The line that states the track's view-direction term, under the
    /// header, and the picture it opens. The line of a track whose patch is at
    /// infinity or missing opens none, and a cluster has no line.
    fn show_term(
        &mut self,
        ui: &mut egui::Ui,
        node: &SceneNode,
        state: &AppState,
        track: &EditableTrack,
        response: &mut TrackBodyResponse,
    ) {
        let Some((_, Some(view))) = &self.term else {
            return;
        };
        if !view.opens {
            ui.add(egui::Label::new(&view.line).truncate());
            return;
        }
        let (id, edited) = (node.id, self.mode() == Some(BodyMode::Edited));
        let hovered = (state.hovered_image)
            .filter(|image| image.recon == id)
            .map(ImageRef::index);
        let disc = &mut self.term_disc;
        let header = egui::CollapsingHeader::new(&view.line)
            .id_salt("view_direction_term")
            .open(Some(self.term_open))
            .wrap_mode(egui::TextWrapMode::Truncate)
            .show_unindented(ui, |ui| {
                let disc = disc.get_or_insert_with(|| term_picture::DrawnDisc::of(ui.ctx(), view));
                term_picture::show_picture(
                    ui,
                    node.recon(),
                    track,
                    view,
                    disc,
                    hovered,
                    |ui, observation, mark| {
                        if mark.hovered() {
                            let image = track.observations[observation].image;
                            response.hovered_image = Some(image as usize);
                        }
                        // The mark stands for its row, and takes the row's
                        // click and Ctrl-click (G12).
                        let click = crate::click::Click::now(ui);
                        table::take_row_clicks(
                            mark,
                            &track.observations[observation],
                            observation,
                            edited,
                            click,
                            RowClick::from(click),
                            &[],
                            response,
                        );
                    },
                );
            })
            .header_response;
        // The header cuts its text short without a tooltip, which a `Label`
        // gives itself.
        let text = egui::WidgetText::from(&view.line);
        let whole = text.into_galley(
            ui,
            Some(egui::TextWrapMode::Extend),
            f32::INFINITY,
            egui::TextStyle::Button,
        );
        let room = header.rect.width() - ui.spacing().indent - ui.spacing().button_padding.x;
        let header = if whole.size().x > room + 0.5 {
            header.on_hover_text(&view.line)
        } else {
            header
        };
        if header.clicked() {
            self.term_open = !self.term_open;
        }
    }

    /// Drop the tiles and hover views mapped into the reference photograph's
    /// colours when the colour model they were mapped through is not the one
    /// `recon` holds, the reference they were mapped to is not `track`'s
    /// reference observation ([`crate::bench::reference_in_use`]), or the
    /// view-direction term is not the one last read
    /// ([`Self::reread_term_if_stale`]), so a recalibration, a drop, an undo,
    /// a redo or a change of reference shows the model, the reference and the
    /// term the node holds now on the frame it lands.
    ///
    /// Run on every frame before anything is drawn, whatever the box holds:
    /// a click ticks the box partway through a frame, after this has run, and
    /// the rows below it then read the mapped pictures on that same frame,
    /// so they must already be the current model's and reference's. Kept
    /// pictures are what can be stale, so with none kept there is nothing to
    /// compare and [`TrackBody::corrected_for`] is cleared; the first picture
    /// mapped after that records the model and the reference it was mapped
    /// through ([`TrackBody::note_mapped_through`]). With pictures kept the
    /// comparison is of one record per image and one vignetting curve and one
    /// response per camera, and of one observation index.
    fn recolour_if_stale(&mut self, recon: &SfmrReconstruction, track: &EditableTrack) {
        if self.corrected_tiles.is_empty() && self.corrected_contexts.is_empty() {
            self.corrected_for = None;
            return;
        }
        let reference = crate::bench::reference_in_use(track);
        let term = self.term_view().and_then(|view| view.term);
        if let Some((model, mapped_to, mapped_by)) = &self.corrected_for {
            if model == recon.colour_model().model()
                && *mapped_to == reference
                && *mapped_by == term
            {
                return;
            }
        }
        self.corrected_tiles.clear();
        self.corrected_contexts.clear();
        self.needs.retain(|(_, picture), _| {
            !matches!(
                picture,
                Picture::CorrectedTile(_) | Picture::CorrectedContext(_)
            )
        });
        self.corrected_for = None;
    }

    /// Record the colour model, the reference and the view-direction term a
    /// picture about to be kept was mapped through, `recon`'s and `track`'s,
    /// where no kept picture has recorded them yet. Every kept picture was
    /// mapped on a frame whose [`Self::recolour_if_stale`] left the kept ones
    /// current, through the model `recon` holds and the reference and the term
    /// `track` has on that frame, so they all share the ones recorded.
    fn note_mapped_through(&mut self, recon: &SfmrReconstruction, track: &EditableTrack) {
        if self.corrected_for.is_none() {
            self.corrected_for = Some((
                recon.colour_model().model().clone(),
                crate::bench::reference_in_use(track),
                self.term_view().and_then(|view| view.term),
            ));
        }
    }

    /// The header's left column: the track's own patch ([`show_track_patch`])
    /// and the *Colour Correction* and *View Direction* boxes under it, as the
    /// *Visibility* box stands under the patch surface beside it.
    fn show_patch_column(
        &mut self,
        ui: &mut egui::Ui,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        patch: Option<egui::TextureId>,
        mode: BodyMode,
        kind: patch::BitmapKind,
    ) {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            show_track_patch(ui, patch, track.stage_kind(), mode, kind);
            self.show_colour_correction(ui, recon, track);
            self.show_view_direction(ui, recon, track);
        });
    }

    /// Take `cells` as what the drawn track's last *Masked Plane Normal*
    /// read, dropping the marks built from other cells.
    fn recell_if_stale(
        &mut self,
        cells: Option<Arc<crate::bench::masked_plane_states::MaskedPlaneCells>>,
    ) {
        let same = match (&self.cells, &cells) {
            (Some(held), Some(now)) => Arc::ptr_eq(held, now),
            (None, None) => true,
            _ => false,
        };
        if !same {
            self.cells = cells;
            self.cell_marks.clear();
        }
    }

    /// The cells `observation`'s row draws in its *Heights* cell and that
    /// cell's hover view, where the track's cells have a row for it,
    /// building them the first time the row asks.
    fn ensure_cell_marks(
        &mut self,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
    ) -> Option<Arc<masked_plane_cells::RowMarks>> {
        let cells = self.cells.as_ref()?;
        if let Some(cached) = self.cell_marks.get(&observation) {
            return cached.clone();
        }
        let surface = self
            .render_surface
            .get_or_insert_with(|| tile::render_surface(recon, track))
            .as_ref();
        let marks =
            masked_plane_cells::row_marks(recon, track, observation, surface, cells).map(Arc::new);
        self.cell_marks.insert(observation, marks.clone());
        marks
    }

    /// The cells `observation`'s row drew, as last built.
    #[cfg(test)]
    fn cell_marks(&self, observation: usize) -> Option<&masked_plane_cells::RowMarks> {
        self.cell_marks.get(&observation)?.as_deref()
    }

    /// The *Colour Correction* box, under the track's own patch: ticked, each
    /// track-stage row of a calibrated image draws its tile in the reference
    /// photograph's colours. Greyed, with why, where it has nothing to draw
    /// ([`colour_correction_refusal`]), keeping what it holds, as *Lock* does
    /// at the cluster stage.
    fn show_colour_correction(
        &mut self,
        ui: &mut egui::Ui,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
    ) {
        let refusal = colour_correction_refusal(recon, track);
        let checkbox = ui.add_enabled(
            refusal.is_none(),
            egui::Checkbox::new(&mut self.colour_correction, COLOUR_CORRECTION_LABEL),
        );
        match refusal {
            Some(why) => {
                checkbox.on_disabled_hover_text(why);
            }
            None => {
                checkbox.on_hover_text(COLOUR_CORRECTION_HOVER);
            }
        }
    }

    /// The *View Direction* box, under *Colour Correction*: ticked, each tile
    /// that box draws in the reference photograph's colours is also brought to
    /// the brightness the track's view-direction term predicts from the
    /// reference's direction. Greyed, with why, while *Colour Correction* is
    /// clear or greyed and for a track with no term, keeping what it holds.
    fn show_view_direction(
        &mut self,
        ui: &mut egui::Ui,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
    ) {
        let refusal = self.view_direction_refusal(recon, track);
        let checkbox = ui.add_enabled(
            refusal.is_none(),
            egui::Checkbox::new(&mut self.view_direction, VIEW_DIRECTION_LABEL),
        );
        match refusal {
            Some(why) => checkbox.on_disabled_hover_text(why),
            None => checkbox.on_hover_text(VIEW_DIRECTION_HOVER),
        };
    }

    /// Why the *View Direction* box has nothing to draw for `track` in
    /// `recon`, or `None` where it has.
    fn view_direction_refusal(
        &self,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
    ) -> Option<&'static str> {
        if self.correction_reference(recon, track).is_none() {
            return Some(VIEW_DIRECTION_WITHOUT_CORRECTION);
        }
        let has_term = self.term_view().is_some_and(|view| view.term.is_some());
        (!has_term).then_some(VIEW_DIRECTION_NO_TERM)
    }

    /// One row's image and the path its photograph is read from, or `None`
    /// for a row or an image the node does not have and when no node is
    /// showing.
    fn photograph(
        &self,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
    ) -> Option<(ImageRef, PathBuf)> {
        let id = self.showing.as_ref().map(|showing| showing.node)?;
        let image = ImageRef::new(id, track.observations.get(observation)?.image as usize);
        let path = crate::state::photograph_path(recon, image.index())?;
        Some((image, path))
    }

    /// `read`'s picture, or `None` when the read of the row's photograph
    /// failed, remembering why in [`TrackBody::read_failures`] for the cell to
    /// say.
    fn unless_failed<T>(
        &mut self,
        observation: usize,
        read: Result<Option<T>, String>,
    ) -> Option<T> {
        read.unwrap_or_else(|why| {
            self.read_failures.insert(observation, why);
            None
        })
    }

    /// Why a read of one row's photograph failed, or `None` when none has
    /// since the track moved.
    fn read_failure(&self, observation: usize) -> Option<&str> {
        self.read_failures.get(&observation).map(String::as_str)
    }

    /// Whether one row's photograph was found waiting for its mipmap by a
    /// read on this frame ([`TrackBody::building`]).
    fn building_mipmap(&self, observation: usize) -> bool {
        self.building.contains(&observation)
    }

    /// The Jacobian at the centre of one row's tile, computing it if this is
    /// the first frame that has asked for it since the track moved. Geometry
    /// alone, so unlike [`Self::ensure_tile`] it never waits on a photograph,
    /// and `None` is always a real answer.
    fn ensure_jacobian(
        &mut self,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
    ) -> Option<patch::PatchJacobian> {
        if let Some(cached) = self.jacobians.get(&observation) {
            return *cached;
        }
        let surface = self
            .render_surface
            .get_or_insert_with(|| tile::render_surface(recon, track))
            .as_ref();
        let jacobian = tile::patch_jacobian(recon, track, observation, surface);
        self.jacobians.insert(observation, jacobian);
        jacobian
    }

    /// The hover view of one row's tile, rendering it if this is the first
    /// frame that has asked for it since the track moved.
    ///
    /// Asked for only while the pointer rests on the tile, so a table of many
    /// rows renders the wider picture for the rows a person looks at and no
    /// others. As with [`Self::ensure_tile`], a photograph not decoded yet is
    /// not cached as a miss.
    fn ensure_context(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
        state: &AppState,
    ) -> Option<&tile::DrawnContext> {
        if !self.contexts.contains_key(&observation) {
            let (image, path) = self.photograph(recon, track, observation)?;
            let surface = self
                .render_surface
                .get_or_insert_with(|| tile::render_surface(recon, track))
                .as_ref();
            let pool = self.regions.pool();
            let context = read_picture(
                &mut self.needs,
                &mut self.unreadable,
                &mut self.building,
                state,
                &path,
                (observation, Picture::Context),
                ctx,
                |src| tile::context(recon, track, observation, surface, src, pool),
            )?;
            let drawn = self.unless_failed(observation, context).map(|context| {
                tile::DrawnContext::new(
                    ctx,
                    context,
                    format!("bench_tile_context_{}_{observation}", image.index()),
                )
            });
            self.contexts.insert(observation, drawn);
        }
        self.contexts.get(&observation).and_then(Option::as_ref)
    }

    /// The track's own patch, uploading it if this is the first frame that has
    /// asked for it since the track moved: the patch bitmap at the track
    /// stage, the template at the cluster stage, `None` where there is
    /// neither.
    fn ensure_track_patch(
        &mut self,
        ctx: &egui::Context,
        label: &str,
        track: &EditableTrack,
    ) -> Option<egui::TextureId> {
        let texture = self.track_patch.get_or_insert_with(|| {
            let image = patch::track_patch_image(track)?;
            Some(ctx.load_texture(
                format!("bench_track_patch_{label}"),
                image,
                egui::TextureOptions::NEAREST,
            ))
        });
        texture.as_ref().map(|texture| texture.id())
    }

    /// The patch surface the header draws, uploading its height picture if
    /// this is the first frame that has asked for it since the track moved.
    fn ensure_surface(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
    ) -> Option<&patch_surface::DrawnSurface> {
        self.surface
            .get_or_insert_with(|| {
                patch_surface::shown_surface(recon, track)
                    .map(|rows| patch_surface::DrawnSurface::new(ctx, rows))
            })
            .as_ref()
    }

    /// The header's patch surface: its height field at the size of the
    /// track's patch beside it, the ramp and its scale under it, and the
    /// *Visibility* box. Draws nothing where the track shows no surface.
    fn show_surface_slot(
        &mut self,
        ui: &mut egui::Ui,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
    ) {
        let Some(drawn) = self.ensure_surface(ui.ctx(), recon, track) else {
            return;
        };
        let heights = drawn.heights.as_ref().map(|(texture, scale)| {
            (
                texture.id(),
                *scale,
                patch_surface::heights_hover(&drawn.rows, *scale),
            )
        });
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            let size = STORED_PATCH_SIZE;
            let (rect, response) =
                ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
            set_widget_name(&response, SURFACE_SLOT_NAME);
            match &heights {
                Some((texture, scale, hover)) => {
                    ui.painter().image(
                        *texture,
                        rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                    response.on_hover_text(hover.as_str());
                    // The ramp under the picture, blue to red, and the
                    // height its ends stand for.
                    let (bar, _) =
                        ui.allocate_exact_size(egui::vec2(size, 5.0), egui::Sense::hover());
                    let steps = 16;
                    for i in 0..steps {
                        let t = (i as f32 + 0.5) / steps as f32;
                        let x0 = bar.left() + bar.width() * i as f32 / steps as f32;
                        let x1 = bar.left() + bar.width() * (i + 1) as f32 / steps as f32;
                        ui.painter().rect_filled(
                            egui::Rect::from_x_y_ranges(x0..=x1, bar.y_range()),
                            0.0,
                            crate::colormap::ramp(
                                t,
                                0.0,
                                1.0,
                                &crate::colormap::DIVERGING_COLORMAP,
                            ),
                        );
                    }
                    ui.label(format!("\u{b1}{scale:.2}"));
                }
                None => {
                    ui.painter()
                        .rect_filled(rect, 2.0, ui.visuals().faint_bg_color);
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "unmeasured",
                        egui::TextStyle::Small.resolve(ui.style()),
                        ui.visuals().weak_text_color(),
                    );
                    response.on_hover_text(patch_surface::UNMEASURED_HOVER);
                }
            }
            if heights.is_some() {
                ui.checkbox(&mut self.show_visibility, patch_surface::VISIBILITY_LABEL)
                    .on_hover_text(patch_surface::VISIBILITY_HOVER);
            }
        });
    }

    /// The visibility overlay of `observation`'s view, where *Visibility* is
    /// ticked and the track shows a measured surface, uploading it the first
    /// time its row asks.
    fn ensure_overlay(
        &mut self,
        ctx: &egui::Context,
        observation: usize,
        image: u32,
    ) -> Option<egui::TextureId> {
        if !self.show_visibility {
            return None;
        }
        let drawn = self.surface.as_ref()?.as_ref()?;
        if !patch_surface::is_measured(&drawn.rows) {
            return None;
        }
        let texture = self.overlays.entry(observation).or_insert_with(|| {
            ctx.load_texture(
                format!("track_view_visibility_{observation}"),
                patch_surface::visibility_image(&drawn.rows, image),
                egui::TextureOptions::NEAREST,
            )
        });
        Some(texture.id())
    }

    /// What the tile's hover view says of `image`'s visibility bits, where
    /// the track shows a measured patch surface: how many of the patch's
    /// texels the view sees.
    fn visibility_caption(&self, image: u32) -> Option<String> {
        let drawn = self.surface.as_ref()?.as_ref()?;
        if !patch_surface::is_measured(&drawn.rows) {
            return None;
        }
        let included = drawn.rows.included_texels();
        let unseen = patch_surface::unseen_texels(&drawn.rows, image);
        Some(format!(
            "\u{2022} Patch surface: this view sees {} of the patch's {included} texels; \
             with Visibility ticked the {unseen} it does not see are tinted cyan on the tile",
            included - unseen
        ))
    }

    /// The stored bitmap at full brightness for the *ZNCC* hover, uploading
    /// it if this is the first frame that has asked for it since the track
    /// moved. `None` where the track has no bitmap at the track stage.
    fn ensure_hover_bitmap(
        &mut self,
        ctx: &egui::Context,
        track: &EditableTrack,
    ) -> Option<egui::TextureId> {
        let texture = self.hover_bitmap.get_or_insert_with(|| {
            let sfmtool_core::bench::Stage::Track(payload) = &track.stage else {
                return None;
            };
            let image = crate::patch_pictures::stored_patch_image(payload.bitmap.as_ref()?.view())?;
            Some(ctx.load_texture("bench_hover_bitmap", image, egui::TextureOptions::NEAREST))
        });
        texture.as_ref().map(|texture| texture.id())
    }

    /// The stored bitmap blurred by `sigma` grid px for one row's *ZNCC*
    /// hover, uploading it if this is the first frame that has asked for it
    /// since the track moved. `None` where the track has no bitmap at the
    /// track stage.
    fn ensure_blurred_bitmap(
        &mut self,
        ctx: &egui::Context,
        track: &EditableTrack,
        observation: usize,
        sigma: f64,
    ) -> Option<egui::TextureId> {
        let texture = self.blurred_bitmaps.entry(observation).or_insert_with(|| {
            let sfmtool_core::bench::Stage::Track(payload) = &track.stage else {
                return None;
            };
            let image = zncc_hover::blurred_bitmap_image(payload.bitmap.as_ref()?.view(), sigma)?;
            Some(ctx.load_texture(
                format!("bench_blurred_bitmap_{observation}"),
                image,
                egui::TextureOptions::NEAREST,
            ))
        });
        texture.as_ref().map(|texture| texture.id())
    }

    /// The crop one row draws beside its tile, cutting it out of the
    /// photograph if this is the first frame that has asked for it since the
    /// track moved. `None` is cached as the tile's is, and, as with the tile,
    /// a photograph not decoded yet is not cached as a miss.
    fn ensure_crop(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
        state: &AppState,
    ) -> Option<&crate::patch_pictures::crop::DrawnCrop> {
        if !self.crops.contains_key(&observation) {
            let drawn = self.drawn_crop(ctx, recon, track, observation, state, false)?;
            self.crops.insert(observation, drawn);
        }
        self.crops.get(&observation).and_then(Option::as_ref)
    }

    /// The hover view of one row's crop, rendering it if this is the first
    /// frame that has asked for it since the track moved. Asked for only while
    /// the pointer rests on the crop, as the tile's hover view is.
    fn ensure_crop_context(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
        state: &AppState,
    ) -> Option<&crate::patch_pictures::crop::DrawnCrop> {
        if !self.crop_contexts.contains_key(&observation) {
            let drawn = self.drawn_crop(ctx, recon, track, observation, state, true)?;
            self.crop_contexts.insert(observation, drawn);
        }
        self.crop_contexts
            .get(&observation)
            .and_then(Option::as_ref)
    }

    /// A row's crop, or with `in_context` its hover view, cut from the
    /// photograph's tiles through the panel's region pool and uploaded.
    ///
    /// The outer `None` is "not yet": no row, or a photograph whose layout or
    /// tiles are not all there yet, which the caller does not remember. The
    /// inner `None` is a crop that cannot be cut from the photograph, which
    /// it does, and a read of the photograph that failed, which
    /// [`TrackBody::read_failures`] says why of.
    fn drawn_crop(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        track: &EditableTrack,
        observation: usize,
        state: &AppState,
        in_context: bool,
    ) -> Option<Option<crate::patch_pictures::crop::DrawnCrop>> {
        let row = track.observations.get(observation)?;
        let (image, path) = self.photograph(recon, track, observation)?;
        let pool = self.regions.pool();
        let (picture, name, options) = if in_context {
            (
                read_picture(
                    &mut self.needs,
                    &mut self.unreadable,
                    &mut self.building,
                    state,
                    &path,
                    (observation, Picture::CropContext),
                    ctx,
                    |src| crop::context(recon, track, observation, src, pool),
                )?,
                format!("bench_crop_context_{}_{observation}", image.index()),
                egui::TextureOptions::LINEAR,
            )
        } else {
            (
                read_picture(
                    &mut self.needs,
                    &mut self.unreadable,
                    &mut self.building,
                    state,
                    &path,
                    (observation, Picture::Crop),
                    ctx,
                    |src| crop::image(recon, track, observation, src, pool),
                )?,
                format!("bench_crop_{}_{observation}", image.index()),
                // Each photograph pixel magnified to a block, as the tile is,
                // so the crop shows the photograph's own resolution.
                crate::patch_pictures::crop::CELL_TEXTURE_OPTIONS,
            )
        };
        Some(self.unless_failed(observation, picture).map(|picture| {
            crate::patch_pictures::crop::DrawnCrop::new(
                ctx,
                picture,
                crate::bench::verdict_color(row.verdict),
                name,
                options,
            )
        }))
    }

    /// The self-similarity surface plot of `observation` for `surface` read
    /// at `tolerance`, drawing it if the row's reading has changed since it
    /// was last drawn, or `None` when the reading has nothing to draw.
    fn ensure_plot(
        &mut self,
        ctx: &egui::Context,
        observation: usize,
        surface: &[f64],
        tolerance: f64,
    ) -> Option<&surface_plot::DrawnPlot> {
        let stale = self
            .plots
            .get(&observation)
            .is_none_or(|(drawn_from, at, _)| {
                drawn_from.as_slice() != surface || at.to_bits() != tolerance.to_bits()
            });
        if stale {
            let drawn = surface_plot::SurfacePlot::new(surface, tolerance).map(|plot| {
                surface_plot::DrawnPlot::new(
                    ctx,
                    plot,
                    format!("bench_self_similarity_{observation}"),
                )
            });
            self.plots
                .insert(observation, (surface.to_vec(), tolerance, drawn));
        }
        self.plots
            .get(&observation)
            .and_then(|(_, _, drawn)| drawn.as_ref())
    }

    /// Drop the rendered tiles when the track they were rendered from has
    /// moved, so a row never shows a picture of a position the observation has
    /// left; and, on every frame, the pictures a row's unreadable photograph
    /// left empty, so they are asked for again
    /// ([`TrackBody::unreadable`]), and the rows found waiting for a
    /// mipmap last frame, which this frame's reads find again
    /// ([`TrackBody::building`]).
    fn retile_if_stale(&mut self, label: &str, track: &std::sync::Arc<EditableTrack>) {
        self.building.clear();
        for observation in std::mem::take(&mut self.unreadable) {
            for pictures in [&mut self.crops, &mut self.crop_contexts] {
                if matches!(pictures.get(&observation), Some(None)) {
                    pictures.remove(&observation);
                }
            }
            if matches!(self.tiles.get(&observation), Some(None)) {
                self.tiles.remove(&observation);
            }
            if matches!(self.contexts.get(&observation), Some(None)) {
                self.contexts.remove(&observation);
            }
            (self.corrected_tiles).retain(|&(of, _), tile| of != observation || tile.is_some());
            (self.corrected_contexts)
                .retain(|&(of, _), context| of != observation || context.is_some());
            self.read_failures.remove(&observation);
        }
        let key = (label.to_string(), HeldTrack::of(track));
        if self.tiles_for.as_ref() == Some(&key) {
            return;
        }
        self.tiles.clear();
        self.jacobians.clear();
        self.contexts.clear();
        self.crops.clear();
        self.crop_contexts.clear();
        self.read_failures.clear();
        self.needs.clear();
        self.unreadable.clear();
        self.blurred_bitmaps.clear();
        self.hover_bitmap = None;
        self.track_patch = None;
        self.surface = None;
        self.render_surface = None;
        self.overlays.clear();
        self.cell_marks.clear();
        self.corrected_tiles.clear();
        self.corrected_contexts.clear();
        self.tiles_for = Some(key);
    }
}

/// A patch ZNCC as a table cell prints it, in percent: the whole-patch
/// reading over the middle one (`92% whole` over `61% mid`).
///
/// The middle ZNCC is the same samples read over the middle square of the
/// patch only, so the pair says whether an agreement is carried by the
/// pixel's own neighbourhood or by its surroundings. Percent carries the same
/// two digits as `0.92` in fewer characters, which keeps the column narrow.
/// `-` stands for a reading that is not there: no whole-patch ZNCC at all, or
/// no middle one beside it, as on a track read back from a committed point. A
/// reading that was taken and came out non-finite prints `NaN`.
pub(crate) fn zncc_text(whole: Option<f64>, middle: Option<f64>) -> String {
    stacked(whole, middle, |value| format!("{:.0}%", 100.0 * value))
}

/// The track stage's *ZNCC* cell: the row's blur-matched score against the
/// stored patch bitmap over its blur-matched middle reading, as [`zncc_text`]
/// prints them, the scores the bars judge. The plain scores are in the cell's
/// hover. The reference's own row reads 100%.
fn track_zncc_text(m: Option<&sfmtool_core::bench::TrackMeasurement>) -> String {
    let Some(m) = m else {
        return "-".to_string();
    };
    zncc_text(m.blur_matched_zncc, m.blur_matched_zncc_middle)
}

/// [`zncc_text`] for a sentence, on one line (`92% / 61%`).
pub(crate) fn zncc_sentence(whole: Option<f64>, middle: Option<f64>) -> String {
    let number = |value: f64| finite_or_nan(value, |v| format!("{:.0}%", 100.0 * v));
    match whole {
        None => "-".to_string(),
        Some(whole) => format!(
            "{} / {}",
            number(whole),
            middle.map_or_else(|| "-".to_string(), number)
        ),
    }
}

/// A ZNCC self-similarity radius as a table cell prints it, in grid px: the
/// whole tile's over its middle square's (`0.4 px whole` over `3+ px mid`), to
/// one decimal, and `3+` for the largest radius the reading searches, which
/// stands for that far or further.
///
/// `-` stands for a reading that is not there, as [`zncc_text`] has it.
fn self_similarity_text(whole: Option<f64>, middle: Option<f64>) -> String {
    stacked(whole, middle, |value| {
        format!("{} px", radius_number(value))
    })
}

/// The *Self-similarity* cell's hover text: the ellipses of the whole and
/// middle readings, in three units, as a small table with a column for each
/// part. `None` where neither part has an ellipse.
///
/// ```text
///            whole                   mid
/// grid px    0.42 × 0.31 at 35°      3+ × 0.80 at 0°
/// image px   0.85 × 0.60 at 41°      5.6+ × 1.6 at 2°
/// world      3.1 × 2.2 mm at 145°    29+ × 7.8 mm at 0°
/// ```
///
/// Each cell is the ellipse's semi-major axis × its semi-minor axis, and the
/// angle of the major axis in whole degrees from 0 to 179, left out where the
/// ellipse is a circle. The grid row is in patch-grid px, and its semi-major
/// axis is the radius the cell prints; its angle runs from the grid's `x`
/// (right) towards its `y` (down). The image row is in the photograph's
/// pixels, its angle from the photograph's `x` towards its `y` (down). The
/// last row is along the patch, its angle from `u` towards `v`, with the unit
/// after the two lengths: the reconstruction's `world_space_unit` scaled to
/// one unit for every length in the hover (`LengthDisplay`, so `0.0031 m`
/// prints `3.1 mm`), or bare and labelled *scene units* where the file names
/// none (in scientific form, `5.4e-4`, where the largest is under 0.001), or
/// as angles in degrees for a patch at infinity. A `+` marks a lower bound,
/// as the cell's `3+` does: the region at the level ran off the square the
/// reading searched, met a shift with no reading that could hide more of it,
/// or reached the largest radius searched, so the true length may be larger.
/// Numbers carry two significant digits; a grid length at the largest radius
/// prints `3+` as the cell does. `-` stands for a value that cannot be
/// computed, as at the cluster stage, which has no patch.
fn self_similarity_ellipse_text(
    whole: Option<&SelfSimilarityEllipseUnits>,
    middle: Option<&SelfSimilarityEllipseUnits>,
    world_space_unit: Option<&str>,
) -> Option<String> {
    if whole.is_none() && middle.is_none() {
        return None;
    }
    let max = max_self_similarity_radius();
    let grid_length = |value: f64, at_least: bool| {
        if value >= max {
            format!("{max:.0}+")
        } else {
            bounded_number(value, at_least)
        }
    };
    let parts = [whole, middle];
    let degrees = parts
        .iter()
        .flatten()
        .any(|units| matches!(units.patch, Some(PatchEllipse::Angle(_))));
    let cells = |f: &dyn Fn(&SelfSimilarityEllipseUnits) -> Option<String>| {
        parts.map(|part| part.and_then(f).unwrap_or_else(|| "-".to_string()))
    };
    let world_label = match (degrees, world_space_unit) {
        (true, _) => "angle".to_string(),
        (false, Some(_)) => "world".to_string(),
        (false, None) => "scene units".to_string(),
    };
    let largest_length = parts
        .iter()
        .flatten()
        .filter_map(|units| match units.patch {
            Some(PatchEllipse::Length(e)) => Some(e.axes[0]),
            _ => None,
        })
        .filter(|value| value.is_finite())
        .fold(None, |most: Option<f64>, value| {
            Some(most.map_or(value, |most| most.max(value)))
        });
    let length_display = LengthDisplay::for_largest(world_space_unit, largest_length);
    let rows: [(String, [String; 2]); 3] = [
        (
            "grid px".to_string(),
            cells(&|units| Some(ellipse_text(&units.grid_px, &grid_length, ""))),
        ),
        (
            "image px".to_string(),
            cells(&|units| {
                units
                    .image_px
                    .map(|e| ellipse_text(&e, &bounded_number, ""))
            }),
        ),
        (
            world_label,
            cells(&|units| {
                Some(match units.patch? {
                    PatchEllipse::Length(e) => {
                        let number =
                            |value: f64, at_least: bool| length_display.number(value, at_least);
                        let unit = length_display
                            .unit
                            .as_deref()
                            .map_or_else(String::new, |unit| format!(" {unit}"));
                        ellipse_text(&e, &number, &unit)
                    }
                    PatchEllipse::Angle(e) => {
                        let number = |value: f64, at_least: bool| {
                            format!("{}\u{b0}", bounded_number(value, at_least))
                        };
                        ellipse_text(&e, &number, "")
                    }
                })
            }),
        ),
    ];
    let width = |k: usize| {
        rows.iter()
            .map(|(_, cells)| cells[k].chars().count())
            .chain(std::iter::once(5))
            .max()
            .unwrap_or(0)
            + 3
    };
    let label_width = rows
        .iter()
        .map(|(label, _)| label.chars().count())
        .max()
        .unwrap_or(0)
        + 3;
    let line = |label: &str, cells: [&str; 2]| {
        let pad =
            |s: &str, n: usize| format!("{s}{}", " ".repeat(n.saturating_sub(s.chars().count())));
        format!(
            "{}{}{}",
            pad(label, label_width),
            pad(cells[0], width(0)),
            cells[1]
        )
        .trim_end()
        .to_string()
    };
    let mut out = vec![line("", ["whole", "mid"])];
    for (label, cells) in &rows {
        out.push(line(label, [&cells[0], &cells[1]]));
    }
    Some(out.join("\n"))
}

/// One ellipse as a hover cell prints it: `major × minor`, each through
/// `number` with its lower bound, then `unit`, then the major axis's angle in
/// whole degrees from 0 to 179 where it has one (`0.42 × 0.31 at 35°`).
fn ellipse_text(
    ellipse: &SelfSimilarityEllipse,
    number: &dyn Fn(f64, bool) -> String,
    unit: &str,
) -> String {
    let [major, minor] = ellipse.axes;
    let [major_at_least, minor_at_least] = ellipse.axes_is_at_least;
    let lengths = format!(
        "{} \u{d7} {}{unit}",
        number(major, major_at_least),
        number(minor, minor_at_least)
    );
    let angle = ellipse.major_angle;
    if angle.is_finite() {
        let degrees = (angle.to_degrees().round() as i64).rem_euclid(180);
        format!("{lengths} at {degrees}\u{b0}")
    } else {
        lengths
    }
}

/// One length to two significant digits, with a `+` where it is a lower bound.
fn bounded_number(value: f64, at_least: bool) -> String {
    let number = finite_or_nan(value, significant);
    if at_least {
        format!("{number}+")
    } else {
        number
    }
}

/// How the self-similarity hover prints the lengths in its world row: the unit
/// it prints them in, the factor that takes a length in the scene's
/// `world_space_unit` to that unit, and whether the numbers are in scientific
/// form. One display serves every length in the hover, so they compare
/// directly.
#[derive(Clone, Debug, PartialEq)]
struct LengthDisplay {
    /// What the scene's lengths are multiplied by.
    factor: f64,
    /// The unit printed after each number, `None` for bare scene units.
    unit: Option<String>,
    /// Print `5.4e-4` rather than `0.00054`.
    scientific: bool,
}

impl LengthDisplay {
    /// The display for lengths whose largest finite value is `largest`, in a
    /// scene whose `world_space_unit` is `unit`.
    ///
    /// - A metric scene (`mm`, `cm`, `m`) keeps its own unit where that puts
    ///   `largest` in [1, 1000), and otherwise takes whichever of `µm`, `mm`
    ///   and `m` does, so `cm` appears only in a scene in `cm`. A length over
    ///   1000 m or under 1 µm takes the nearer end, `m` or `µm`.
    /// - A scene in `ft` prints in `in` where `largest` is under 1 ft; a scene
    ///   in `in` stays in `in`.
    /// - Bare scene units are not converted, and print in scientific form
    ///   where `largest` is under 0.001.
    ///
    /// With no finite positive length, or a unit outside the list above, the
    /// lengths print as they are, after the scene's own unit.
    fn for_largest(unit: Option<&str>, largest: Option<f64>) -> Self {
        let as_is = Self {
            factor: 1.0,
            unit: unit.map(str::to_string),
            scientific: false,
        };
        let Some(largest) = largest.filter(|value| *value > 0.0) else {
            return as_is;
        };
        // A factor of 1000 apart, so exactly one of them puts a length from
        // 1 µm to 1000 m in [1, 1000).
        const STEPS: [(&str, f64); 3] = [("m", 1.0), ("mm", 1e-3), ("\u{b5}m", 1e-6)];
        let fits = |value: f64| (1.0..1000.0).contains(&value);
        match unit {
            None => Self {
                scientific: largest < 1e-3,
                ..as_is
            },
            Some(scene @ ("mm" | "cm" | "m")) => {
                let metres = sfmtool_core::world_space_unit_in_metres(scene)
                    .expect("mm, cm and m are world-space units");
                let in_metres = largest * metres;
                let (name, size) = if fits(largest) {
                    (scene, metres)
                } else if let Some(&step) = STEPS.iter().find(|(_, size)| fits(in_metres / size)) {
                    step
                } else if in_metres >= 1000.0 {
                    STEPS[0]
                } else {
                    STEPS[STEPS.len() - 1]
                };
                Self {
                    factor: metres / size,
                    unit: Some(name.to_string()),
                    scientific: false,
                }
            }
            Some("ft") if largest < 1.0 => Self {
                factor: 12.0,
                unit: Some("in".to_string()),
                scientific: false,
            },
            Some(_) => as_is,
        }
    }

    /// One length in this display, without its unit: two significant digits
    /// (or scientific form), and a `+` on a lower bound.
    fn number(&self, value: f64, at_least: bool) -> String {
        let value = value * self.factor;
        let mut number = finite_or_nan(value, |v| {
            if self.scientific {
                format!("{v:.1e}")
            } else {
                significant(v)
            }
        });
        if at_least {
            number.push('+');
        }
        number
    }
}

/// A non-negative number to two significant digits, judged after rounding so
/// that `9.96` prints `10` rather than `10.0`. From 10 up it prints whole,
/// which keeps every whole digit from 100 up: `123.4` prints `123`.
fn significant(value: f64) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    let digits = |v: f64| (1 - v.abs().log10().floor() as i32).max(0) as usize;
    let decimals = digits(value);
    let scale = 10f64.powi(decimals as i32);
    let rounded = (value * scale).round() / scale;
    format!("{:.*}", digits(rounded).min(decimals), rounded)
}

/// A whole-patch reading over its middle's, as a two-reading cell prints them:
/// each through `number`, with the name of the part it reads (`93% whole` over
/// `89% mid`).
///
/// A missing whole reading prints `-` alone, since there is nothing to name;
/// a missing middle beside a whole prints `- mid`, as on a track read back from
/// a committed point. A reading that was taken and came out non-finite prints
/// `NaN`.
fn stacked(whole: Option<f64>, middle: Option<f64>, number: impl Fn(f64) -> String) -> String {
    let Some(whole) = whole else {
        return "-".to_string();
    };
    let number = |value: f64| finite_or_nan(value, &number);
    format!(
        "{} whole\n{} mid",
        number(whole),
        middle.map_or_else(|| "-".to_string(), number)
    )
}

/// `number(value)` for a finite value, and `NaN` for one that is not.
fn finite_or_nan(value: f64, number: impl Fn(f64) -> String) -> String {
    if value.is_finite() {
        number(value)
    } else {
        "NaN".to_string()
    }
}

/// The largest radius the self-similarity reading searches, in grid px: the
/// value that reads "this far or further".
fn max_self_similarity_radius() -> f64 {
    f64::from(sfmtool_core::patch::self_similarity::SelfSimilarityParams::default().max_radius)
}

/// One self-similarity radius as the cell and the grid's hover print it: to
/// one decimal (`0.4`, `1.3`), and `3+` at the maximum, which reads "that far
/// or further".
fn radius_number(value: f64) -> String {
    if !value.is_finite() {
        return "NaN".to_string();
    }
    let max = max_self_similarity_radius();
    if value >= max {
        return format!("{max:.0}+");
    }
    format!("{value:.1}")
}

/// What the bars say about one measured observation: each reading's check,
/// and the verdict the bars propose for it were its verdict unpinned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Judgement {
    /// What each bar says about the reading it judges.
    pub(crate) checks: BarChecks,
    /// The verdict the bars propose, with one `in` per image kept.
    pub(crate) proposal: Verdict,
    /// Whether the reading found the row's ray grazing the patch plane
    /// (`Unmeasured::Grazing`), which the bars propose `out` whatever its
    /// readings.
    pub(crate) grazing: bool,
}

/// The two three-by-three grids a row draws: the ZNCC grid and the
/// self-similarity grid of the measurement its stage carries.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct RowGrids {
    /// The ZNCC of each cell, `grid[row][col]` from the top-left cell.
    pub(crate) zncc: Option<[[f64; 3]; 3]>,
    /// The ZNCC self-similarity radius of each cell, in grid px.
    pub(crate) radius: Option<[[f64; 3]; 3]>,
    /// The ellipse of each cell's self-similarity region, in grid px.
    pub(crate) radius_ellipse: Option<[[SelfSimilarityEllipse; 3]; 3]>,
}

/// The whole tile's self-similarity radius of `observation` at `stage`.
fn row_radius(observation: &Observation, stage: StageKind) -> Option<f64> {
    match stage {
        StageKind::Cluster => observation.cluster.as_ref()?.zncc_self_similarity_radius,
        StageKind::Track => observation.track.as_ref()?.zncc_self_similarity_radius,
    }
}

/// The whole tile's and the middle's self-similarity ellipses of
/// `observation` at `stage`, or none while the evaluation is refused or
/// failed, when the row's cells print `-` too.
fn row_ellipse(
    observation: &Observation,
    stage: StageKind,
    evaluation: &Evaluation,
) -> [Option<SelfSimilarityEllipseUnits>; 2] {
    if matches!(evaluation, Evaluation::Refused(_) | Evaluation::Failed(_)) {
        return [None, None];
    }
    match stage {
        StageKind::Cluster => observation.cluster.as_ref().map_or([None, None], |m| {
            [
                m.zncc_self_similarity_ellipse,
                m.zncc_self_similarity_ellipse_middle,
            ]
        }),
        StageKind::Track => observation.track.as_ref().map_or([None, None], |m| {
            [
                m.zncc_self_similarity_ellipse,
                m.zncc_self_similarity_ellipse_middle,
            ]
        }),
    }
}

/// The whole tile's self-similarity surface of `observation` at `stage` and
/// the tolerance it was judged by, or `None` when there is none, including
/// while the evaluation is refused or failed.
fn row_surface<'a>(
    observation: &'a Observation,
    stage: StageKind,
    evaluation: &Evaluation,
) -> Option<(&'a [f64], f64)> {
    if matches!(evaluation, Evaluation::Refused(_) | Evaluation::Failed(_)) {
        return None;
    }
    let (surface, tolerance) = match stage {
        StageKind::Cluster => observation.cluster.as_ref().map(|m| {
            (
                m.zncc_self_similarity_surface.as_deref(),
                m.zncc_self_similarity_tolerance,
            )
        })?,
        StageKind::Track => observation.track.as_ref().map(|m| {
            (
                m.zncc_self_similarity_surface.as_deref(),
                m.zncc_self_similarity_tolerance,
            )
        })?,
    };
    Some((surface?, tolerance?))
}

/// The grids of `observation` at `stage`, or none while the evaluation is
/// refused or failed, when the row's cells print `-` too.
fn row_grids(observation: &Observation, stage: StageKind, evaluation: &Evaluation) -> RowGrids {
    if matches!(evaluation, Evaluation::Refused(_) | Evaluation::Failed(_)) {
        return RowGrids::default();
    }
    match stage {
        StageKind::Cluster => observation
            .cluster
            .as_ref()
            .map_or_else(RowGrids::default, |m| RowGrids {
                zncc: m.zncc_grid,
                radius: m.zncc_self_similarity_radius_grid,
                radius_ellipse: m.zncc_self_similarity_ellipse_grid,
            }),
        StageKind::Track => observation
            .track
            .as_ref()
            .map_or_else(RowGrids::default, |m| RowGrids {
                zncc: m.blur_matched_zncc_grid,
                radius: m.zncc_self_similarity_radius_grid,
                radius_ellipse: m.zncc_self_similarity_ellipse_grid,
            }),
    }
}

/// The colour a ZNCC grid cell is drawn in: red at `0.5` and below, green at
/// `1`, through yellow between. `None` for a cell with no reading.
pub(crate) fn zncc_cell_color(zncc: f64) -> Option<egui::Color32> {
    zncc.is_finite()
        .then(|| red_to_green(((zncc - 0.5) / 0.5).clamp(0.0, 1.0)))
}

/// The colour a self-similarity grid cell is drawn in: green under 1, where
/// a match locks within a pixel; yellow from 1 to 2; orange from 2 to under
/// the largest radius searched; and red at it, which reads "that far or
/// further". `None` for a cell with no reading.
fn self_similarity_cell_color(radius: f64) -> Option<egui::Color32> {
    if !radius.is_finite() {
        return None;
    }
    let t = if radius >= max_self_similarity_radius() {
        0.0
    } else if radius >= 2.0 {
        0.25
    } else if radius >= 1.0 {
        0.5
    } else {
        1.0
    };
    Some(red_to_green(t))
}

/// Red at `0`, yellow at `0.5`, green at `1`.
fn red_to_green(t: f64) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let red = (2.0 * (1.0 - t)).min(1.0);
    let green = (2.0 * t).min(1.0);
    egui::Color32::from_rgb((220.0 * red) as u8, (200.0 * green) as u8, 40)
}

/// The text after the minimum-ZNCC box in the threshold row: the unit and the
/// name the ZNCC cell's first line prints with. In one constant so the tests
/// aim at the text drawn.
const MIN_ZNCC_LABEL: &str = "% whole";

/// The minimum-ZNCC box's name in the accessibility tree and `get_widgets`,
/// in the words of its column and the text after it.
const MIN_ZNCC_NAME: &str = "minimum ZNCC whole (%)";

/// The minimum-ZNCC box's hover text.
const MIN_ZNCC_TIP: &str = "The lowest whole-patch ZNCC a sighting may have. A row whose \
    whole ZNCC is under it is painted out.";

/// The text after the minimum-middle-ZNCC box, under the one above.
const MIN_ZNCC_MIDDLE_LABEL: &str = "% mid";

/// The minimum-middle-ZNCC box's name.
const MIN_ZNCC_MIDDLE_NAME: &str = "minimum ZNCC mid (%)";

/// The minimum-middle-ZNCC box's hover text.
const MIN_ZNCC_MIDDLE_TIP: &str = "The lowest middle ZNCC a sighting may have, read over the \
    centred square half the patch's width. A row whose middle ZNCC is under it is painted out. \
    0 turns the bar off.";

/// The name of the field *Rename* opens.
const RENAME_NAME: &str = "item name";

/// The first geometry search box's label, above the table: its bar judges no
/// column, so it does not sit in the threshold row.
const GEOMETRY_SEARCH_LABEL: &str = "geometry search min relative ZNCC (%)";

/// The geometry search box's hover text.
const GEOMETRY_SEARCH_TIP: &str = "The bar Find matches by geometry admits a photograph by: its \
    ZNCC to the track's reference appearance, as a percent of the track's own agreement with \
    that reference. It judges no row, so moving it changes no verdict.";

/// The second geometry search box's label, under the first.
const GEOMETRY_SEARCH_LONG_MOVE_LABEL: &str = "geometry search min relative ZNCC, long move (%)";

/// The second geometry search box's hover text.
const GEOMETRY_SEARCH_LONG_MOVE_TIP: &str = "The bar Find matches by geometry asks as well of a \
    photograph in which it found the patch further from its projection than half the maximum \
    Shift, which is how far it looks. A match that far off is more likely another piece of \
    surface that looks alike. It judges no row.";

/// A box over a `0 ..= 1` bar that shows and takes the value in percent, in
/// whole steps: `70` for a stored `0.7`, half a percent per point dragged. A
/// typed value may carry a trailing `%`.
fn percent(value: egui::DragValue<'_>) -> egui::DragValue<'_> {
    value
        .range(0.0..=1.0)
        .speed(0.005)
        .max_decimals(2)
        .custom_formatter(|value, _| format!("{:.0}", 100.0 * value))
        .custom_parser(parse_percent)
}

/// A typed percent as the `0 ..= 1` value it stands for, or `None` when it is
/// not a number.
fn parse_percent(text: &str) -> Option<f64> {
    let number = text.trim().trim_end_matches('%').trim();
    number.parse::<f64>().ok().map(|v| v / 100.0)
}

/// What the boxes' value fields say when hovered: the mode's own hint, or the
/// sentence they are greyed with.
#[derive(Clone, Copy)]
pub(super) enum BoxHover<'a> {
    /// Enabled, with this hint.
    Tip(&'a str),
    /// Greyed, with this refusal.
    Refused(&'a str),
}

impl BoxHover<'_> {
    /// Whether the boxes take input.
    pub(super) fn enabled(self) -> bool {
        matches!(self, Self::Tip(_))
    }
}

/// What names a threshold box in the accessibility tree and `get_widgets`.
#[derive(Clone, Copy)]
pub(super) enum BoxName<'a> {
    /// A name of its own, for a box that the text beside it does not name:
    /// the threshold row's boxes are followed by a unit and a reading's name.
    Own(&'a str),
    /// The label drawn beside it, which names it.
    LabelledBy(egui::Id),
}

/// How the boxes moved on one frame.
#[derive(Default)]
pub(super) struct BoxesMoved {
    /// A box is being dragged.
    pub(super) sliding: bool,
    /// A drag ended, or a typed value or an arrow key changed a box.
    pub(super) released: bool,
}

impl BoxesMoved {
    /// Fold in how another box moved on the same frame.
    pub(super) fn merge(&mut self, other: BoxesMoved) {
        self.sliding |= other.sliding;
        self.released |= other.released;
    }
}

/// One threshold box over `value`, greyed when `hover` is a refusal.
///
/// Each bar is a box that is dragged left and right to change it, or clicked
/// to type into: a slider's rail beside the box would say nothing the box
/// does not.
pub(super) fn bar_box(
    ui: &mut egui::Ui,
    value: egui::DragValue<'_>,
    name: BoxName<'_>,
    hover: BoxHover<'_>,
) -> BoxesMoved {
    // A typed value lands when the field is left, not per keystroke, so
    // typing "90" is one change and not two.
    let r = ui.add_enabled(hover.enabled(), value.update_while_editing(false));
    let r = match name {
        BoxName::Own(name) => {
            set_widget_name(&r, name);
            r
        }
        BoxName::LabelledBy(label) => r.labelled_by(label),
    };
    let r = match hover {
        BoxHover::Refused(why) => r.on_disabled_hover_text(why),
        BoxHover::Tip(tip) => r.on_hover_text(tip),
    };
    BoxesMoved {
        sliding: r.dragged(),
        // A drag ends in its release; a typed value or an arrow key changes
        // the value with no drag at all.
        released: r.drag_stopped() || (r.changed() && !r.dragged()),
    }
}

/// The geometry search's two bars, above the table, each on a line of its own
/// after its label. They judge no column, so they have no place in the
/// threshold row under the headings; they are still the track's bars, and
/// apply with them.
fn geometry_search_boxes(
    ui: &mut egui::Ui,
    bars: &mut Thresholds,
    hover: BoxHover<'_>,
) -> BoxesMoved {
    let mut moved = BoxesMoved::default();
    for (label, tip, bar) in [
        (
            GEOMETRY_SEARCH_LABEL,
            GEOMETRY_SEARCH_TIP,
            &mut bars.geometry_search_min_relative_zncc,
        ),
        (
            GEOMETRY_SEARCH_LONG_MOVE_LABEL,
            GEOMETRY_SEARCH_LONG_MOVE_TIP,
            &mut bars.geometry_search_min_relative_zncc_long_move,
        ),
    ] {
        ui.horizontal(|ui| {
            let label = ui
                .add_enabled(hover.enabled(), egui::Label::new(label))
                .on_hover_text(tip);
            moved.merge(bar_box(
                ui,
                percent(egui::DragValue::new(bar)),
                BoxName::LabelledBy(label.id),
                hover,
            ));
        });
    }
    moved
}

/// The hover text of a box in Edited mode.
const EDITED_BARS_TIP: &str = "Applies to the track when released: one version, which Undo \
    reverses";

/// The hover text of a box in Viewed mode.
const VIEWED_BARS_TIP: &str = "Judges the readings and the Verdict column by this bar, and \
    changes nothing on the point. The bars are kept for the session, and a point put on the \
    bench from here takes them.";

/// The text after the shift box in the threshold row, the unit the Shift
/// cell prints in. The box is the bar the painting judges a shift by, the
/// radius the evaluation looks for each peak within, and the bound on how far
/// a fit may move a sighting.
const MAX_SHIFT_LABEL: &str = "px";

/// The shift box's name.
const MAX_SHIFT_NAME: &str = "maximum Shift (px)";

/// The shift box's hover text.
const MAX_SHIFT_TIP: &str = "The largest shift a sighting may have, in patch-grid px: how \
    far the correlation peak may sit from where the sighting is. The evaluation looks for each \
    peak within this distance, a row whose peak is further is painted out, and a fit moves no \
    sighting further than this.";

/// The text after the self-similarity box in the threshold row, the unit and
/// the name of the self-similarity cell's first line. The box is the largest
/// ZNCC self-similarity radius an observation's whole tile may have.
const MAX_SELF_SIMILARITY_LABEL: &str = "px whole";

/// The self-similarity box's name.
const MAX_SELF_SIMILARITY_NAME: &str = "maximum Self-similarity whole (px)";

/// The self-similarity box's hover text.
const MAX_SELF_SIMILARITY_TIP: &str = "The largest ZNCC self-similarity radius a sighting's \
    own tile may have, in patch-grid px: how far the tile can slide over itself and still \
    match. A row whose whole tile reads further than this is painted out, since a match \
    cannot pin its position, as along a straight edge or over a flat patch. At 3, the largest \
    radius read, it turns nothing out.";

/// The text after the projection error box in the threshold row, the unit of
/// the *Proj. err* cell's first line. The box is the largest reprojection
/// error an observation may have.
const MAX_PROJECTION_ERROR_LABEL: &str = "px";

/// The projection error box's name.
const MAX_PROJECTION_ERROR_NAME: &str = "maximum Proj. err (px)";

/// The projection error box's hover text.
const MAX_PROJECTION_ERROR_TIP: &str = "The largest reprojection error a sighting may have, in \
    the photograph's pixels: how far it may sit from where the track's point projects. A row \
    further than this is painted out. The bar judges the point as much as the sighting: when \
    every row fails it, the point is off rather than the sightings. Track stage only, and 0 \
    turns it off.";

/// A kept-at-seed row's menu entry, which puts the sighting where the fit's
/// walk would have taken it.
const ACCEPT_WALK_LABEL: &str = "Accept walk";

/// A track-stage row's menu entry, which makes the row the track's reference,
/// the row its patch bitmap is rendered from, and pins it.
const SET_REFERENCE_LABEL: &str = "Set as reference";

/// The toolbar entry that turns the patch to the one plane its views agree
/// on, fitted to the photographs view by view.
const GROWN_PLANE_NORMAL_LABEL: &str = "Grown Plane Normal";

/// The toolbar entry that runs Grown Plane Normal and then turns the patch to
/// the plane fitted to only the cells around the point that lie on it.
const MASKED_PLANE_NORMAL_LABEL: &str = sfmtool_core::bench::MASKED_PLANE_NORMAL;

/// The toolbar entry that opens the dialog of the two normal steps' settings.
const NORMAL_WITH_SETTINGS_LABEL: &str = "Normal With Settings...";

/// The Edited-mode checkbox that says whether Image Detail's dot drag moves the
/// patch or one sighting, in one constant so the tests aim at the label drawn.
const LOCK_LABEL: &str = "Lock";

/// The label of the box that draws the rows' tiles in the reference
/// photograph's colours.
pub(super) const COLOUR_CORRECTION_LABEL: &str = "Colour Correction";

/// The *Colour Correction* box's hover text.
const COLOUR_CORRECTION_HOVER: &str = "Draw each row's tile, and its hover view, in the \
    colours of the reference photograph, the one the track's patch above is rendered from: \
    the colour model's record of the row's photograph applied and the reference \
    photograph's taken out again, so that where the model is right each tile matches the \
    track's patch in brightness and colour however its photograph was exposed. The \
    reference's own row is drawn as rendered. A value brighter than white is drawn white. A \
    row whose image is not calibrated keeps its tile as rendered and is marked not \
    calibrated. Only the drawing changes: every reading, bar and verdict is taken on the \
    tiles as rendered, and the track's own patch is drawn as stored";

/// Why *Colour Correction* is greyed at the cluster stage.
const COLOUR_CORRECTION_AT_CLUSTER: &str = "At the cluster stage a row's tile is the grid \
    the refinement kernel samples, not the patch rendered from its photograph, so it is drawn \
    as read. Move the track to the track stage to see its tiles in the reference \
    photograph's colours.";

/// Why *Colour Correction* is greyed where no image is calibrated.
const COLOUR_CORRECTION_NONE_CALIBRATED: &str = "No image of this reconstruction is \
    calibrated in its colour model, so every tile would be drawn as rendered. Calibrate \
    Colour Model, on the reconstruction's context menu in the Scene tree, calibrates it.";

/// Why *Colour Correction* is greyed where the track has no reference
/// observation.
const COLOUR_CORRECTION_NO_REFERENCE: &str = "The track's patch is not the render of one \
    row: it has none yet, or it is a mean of the views an older file stores, or a bitmap for \
    judging. So there is no reference photograph to draw the rows in the colours of.";

/// Why *Colour Correction* is greyed where the reference observation's image
/// is not calibrated.
const COLOUR_CORRECTION_REFERENCE_NOT_CALIBRATED: &str = "The image of the reference row, \
    the row the track's patch is rendered from, is not calibrated in the colour model, so it \
    has no colour record and there are no reference colours to draw the rows in.";

/// The label of the box that brings the tiles *Colour Correction* maps to the
/// brightness the view-direction term predicts from the reference's direction.
pub(super) const VIEW_DIRECTION_LABEL: &str = "View Direction";

/// The *View Direction* box's hover text.
const VIEW_DIRECTION_HOVER: &str = "Draw each tile that Colour Correction draws in the \
    reference photograph's colours at the brightness the point's view-direction term predicts \
    from the reference photograph's direction, so that where the term is right each tile \
    matches the track's patch although it was seen from another direction. The tile's light \
    is multiplied by the term from the reference's direction over the term from its own. Only \
    the drawing changes: every reading, bar and verdict is taken on the tiles as rendered";

/// Why *View Direction* is greyed while *Colour Correction* is not in effect.
const VIEW_DIRECTION_WITHOUT_CORRECTION: &str = "View Direction changes the tiles that Colour \
    Correction draws in the reference photograph's colours. Tick Colour Correction, where it \
    can be ticked, first.";

/// Why *View Direction* is greyed for a track with no view-direction term.
const VIEW_DIRECTION_NO_TERM: &str = "This track has no view-direction term, which says how \
    the brightness of its patch changes with the direction it is seen from. The View \
    direction line above says why where it is known.";

/// The word over the tile of a row whose image is not calibrated, with
/// *Colour Correction* in effect.
pub(super) const NOT_CALIBRATED_MARK: &str = "not calibrated";

/// The reference photograph *Colour Correction* draws `track`'s rows in the
/// colours of in `recon` ([`tile::reference_colour`]), or why the box has
/// nothing to draw: at the cluster stage, whose tiles are not renders of the
/// patch; where no image of `recon` is calibrated; where the track has no
/// reference observation; and where the reference's image is not calibrated.
fn colour_correction_reference<'a>(
    recon: &'a SfmrReconstruction,
    track: &'a EditableTrack,
) -> Result<tile::ReferenceColour<'a>, &'static str> {
    if track.stage_kind() == StageKind::Cluster {
        return Err(COLOUR_CORRECTION_AT_CLUSTER);
    }
    if !tile::any_image_calibrated(recon) {
        return Err(COLOUR_CORRECTION_NONE_CALIBRATED);
    }
    tile::reference_colour(recon, track).map_err(|why| match why {
        tile::NoReferenceColour::NoReference => COLOUR_CORRECTION_NO_REFERENCE,
        tile::NoReferenceColour::NotCalibrated => COLOUR_CORRECTION_REFERENCE_NOT_CALIBRATED,
    })
}

/// Why the *Colour Correction* box has nothing to draw for `track` in
/// `recon`, or `None` where it has ([`colour_correction_reference`]).
fn colour_correction_refusal(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
) -> Option<&'static str> {
    colour_correction_reference(recon, track).err()
}

/// What one row is drawn through with *Colour Correction* in effect: the
/// colour record of its photograph, `reference`, and what `term`, the
/// view-direction term in effect, multiplies its light by
/// ([`term_picture::TermView::tile_gain`]); or `None` where the row's image is
/// not calibrated ([`tile::colour_record`]).
fn row_correction<'a>(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    reference: tile::ReferenceColour<'a>,
    term: Option<&term_picture::TermView>,
) -> Option<tile::Correction<'a>> {
    let record = tile::colour_record(recon, track.observations.get(observation)?.image)?;
    let light_gain = term.and_then(|term| term.tile_gain(observation, reference.observation));
    Some(tile::Correction {
        record,
        reference,
        light_gain,
    })
}

/// How a row's tile is coloured as the *Patch* cell draws it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TileColour {
    /// As rendered: *Colour Correction* is clear or greyed.
    AsRendered,
    /// In the reference photograph's colours, through the row's photograph's
    /// colour record and the reference's.
    Corrected,
    /// As [`Self::Corrected`], and brought to the brightness the track's
    /// view-direction term predicts from the reference's direction: *View
    /// Direction* is in effect too.
    CorrectedToReferenceDirection,
    /// As rendered, being the reference's own row: *Colour Correction* is in
    /// effect, and the row's photograph is the reference photograph.
    Reference,
    /// As rendered, with [`NOT_CALIBRATED_MARK`] over it: *Colour Correction*
    /// is in effect and the row's image is not calibrated.
    NotCalibrated,
}

impl TileColour {
    /// The line the tile's hover view adds under its own, or `None` with
    /// *Colour Correction* not in effect.
    pub(super) fn caption(self) -> Option<&'static str> {
        match self {
            Self::AsRendered => None,
            Self::Corrected => Some(
                "\u{2022} Colour: in the reference photograph's colours, through this \
                 photograph's colour record and the reference's, so that where the colour \
                 model is right it matches the track's patch",
            ),
            Self::CorrectedToReferenceDirection => Some(
                "\u{2022} Colour: in the reference photograph's colours, through this \
                 photograph's colour record and the reference's, and at the brightness the \
                 point's view-direction term predicts from the reference's direction, so that \
                 where the colour model is right it matches the track's patch",
            ),
            Self::Reference => Some(
                "\u{2022} Colour: as rendered, since this is the reference photograph, the \
                 one the track's patch is rendered from and the other rows are drawn in the \
                 colours of",
            ),
            Self::NotCalibrated => Some(
                "\u{2022} Colour: as rendered, since this image is not calibrated in the \
                 colour model and has no colour record to draw it through",
            ),
        }
    }
}

/// Why *Lock* is greyed at the cluster stage.
const LOCK_AT_CLUSTER: &str = "A cluster has no shared patch: every sighting is \
    already moved on its own, locked or not.";

/// What the greyed *Lock* box says while Surface Tiling Mode holds it on.
const LOCK_HELD_BY_SURFACE_TILING: &str = "Surface Tiling Mode holds Lock on: dragging a \
    sighting's dot in Image Detail slides the patch, every sighting following it, so each \
    drag is a move the mode's sequence follows. Clear Surface Tiling Mode first to be \
    able to clear Lock";

/// The observation row's context-menu entry, in one constant, as the Image
/// Detail menu's entries are: the label is quoted in a refusal and read back by
/// a test, and three spellings of one entry would drift.
const SEARCH_DESCRIPTORS_LABEL: &str = "Find matches by SIFT query";

/// The track-stage geometry search entry. It is separate from the SIFT label
/// because it reads poses and photographs, and requires no SIFT index.
const SEARCH_GEOMETRY_LABEL: &str = "Find matches by geometry";

/// What the toolbar says while an evaluation of the focused item's current
/// inputs is running or waiting to start, and what each row's status cell says
/// then.
pub(crate) const EVALUATING_LABEL: &str = "Evaluating\u{2026}";

/// What the toolbar says once the numbers are the evaluation of the track as
/// it stands.
pub(crate) const EVALUATED_LABEL: &str = "Evaluated";

/// The status cell of a row whose track has no evaluation of its current
/// inputs and gets none until a step changes them.
const NOT_EVALUATED: &str = "not evaluated";

/// Where the focused item's evaluation stands, at the head of the toolbar.
///
/// There is no *Evaluate* button: every change to an input of the evaluation
/// evaluates the track again (`specs/gui/bench.md` § "Live evaluation"), so
/// what the panel owes the person is which state the numbers below are in. A
/// track that cannot be evaluated, or whose evaluation failed, says why in the
/// sentence the refusal or the failure carries.
///
/// *Evaluated* and *Evaluating…* are drawn in a slot of one size, that of the
/// wider: an evaluation lands at any moment after an edit, and an entry after
/// it that moved, or took another id, would lose the click being aimed at it.
fn show_evaluation(ui: &mut egui::Ui, evaluation: &Evaluation) {
    match evaluation {
        Evaluation::Current => {
            evaluation_slot(ui).weak(EVALUATED_LABEL).on_hover_text(
                "The numbers below are the evaluation of the track as it stands. Every \
                 change to it is evaluated again as it is made",
            );
        }
        Evaluation::Evaluating => {
            let mut ui = evaluation_slot(ui);
            ui.spinner();
            ui.weak(EVALUATING_LABEL).on_hover_text(
                "The track has changed since its numbers were measured, and it is being \
                 evaluated again. The greyed numbers below are the last evaluation's",
            );
        }
        Evaluation::Refused(why) | Evaluation::Failed(why) => {
            ui.colored_label(ui.visuals().warn_fg_color, why.as_str());
        }
    }
}

/// The slot both states are drawn in: as wide as the spinner with
/// *Evaluating…* or as *Evaluated*, whichever is wider, in the current font.
fn evaluation_slot(ui: &mut egui::Ui) -> egui::Ui {
    let (evaluating, evaluated) = (
        body_size(ui, EVALUATING_LABEL),
        body_size(ui, EVALUATED_LABEL),
    );
    let spinner = ui.spacing().interact_size.y;
    let width = (spinner + ui.spacing().item_spacing.x + evaluating.x).max(evaluated.x);
    fixed_slot(
        ui,
        egui::vec2(width, spinner.max(evaluating.y).max(evaluated.y)),
    )
}

/// The size `text` takes on one line in the body font.
fn body_size(ui: &egui::Ui, text: &str) -> egui::Vec2 {
    let font = egui::TextStyle::Body.resolve(ui.style());
    ui.painter()
        .layout_no_wrap(text.to_string(), font, ui.visuals().text_color())
        .size()
}

/// A place of `size` in the row, which wraps as one item, for contents drawn
/// from its left.
fn fixed_slot(ui: &mut egui::Ui, size: egui::Vec2) -> egui::Ui {
    // Rounded up, so that a label of exactly this width does not wrap.
    let (rect, _) = ui.allocate_exact_size(size.ceil(), egui::Sense::hover());
    let layout = egui::Layout::left_to_right(egui::Align::Center);
    ui.new_child(egui::UiBuilder::new().max_rect(rect).layout(layout))
}

/// `text` in a slot at least as wide as `widest`, so that what follows it
/// stays where it is while the text changes within that width.
fn held_label(ui: &mut egui::Ui, text: &str, widest: &str) {
    let size = body_size(ui, text).max(body_size(ui, widest));
    fixed_slot(ui, size).label(text);
}

/// The header in Edited mode: what the focused item is, what the last
/// evaluation of it made of it, and at the track stage its summary. Returns
/// whether its go-to button was clicked.
///
/// `point_id` is the ID of the point the track was read from, when that point
/// is still in the version at the cursor. It carries the copy and the go-to
/// buttons the Viewed header draws beside a point ID, so an ID copied here is
/// one the *Go to Point* dialog takes back. A track put on the bench from a
/// point is labelled with that ID unless it was renamed, and the ID is then
/// printed once, as the label.
fn show_header(
    ui: &mut egui::Ui,
    label: &str,
    track: &EditableTrack,
    point_id: Option<&str>,
    summary: Option<&HeaderSummary>,
) -> bool {
    use crate::track_view::header_buttons::{copy_button, goto_button};
    let (kept, out) = track.verdict_counts();
    let pinned = track.observations.iter().filter(|o| o.pinned).count();
    let mut goto_clicked = false;
    ui.horizontal_wrapped(|ui| {
        if matches!(&track.stage, Stage::Track(p) if p.at_infinity) {
            crate::track_view::infinity_mark(ui);
        }
        match point_id {
            Some(id) if id == label => {
                ui.label(egui::RichText::new(label).monospace().strong());
            }
            Some(id) => {
                ui.label(egui::RichText::new(label).strong());
                ui.weak("· point");
                ui.label(egui::RichText::new(id).monospace());
            }
            None => {
                ui.label(egui::RichText::new(label).strong());
            }
        }
        if let Some(id) = point_id {
            if copy_button(ui, "Copy Point ID") {
                ui.ctx().copy_text(id.to_string());
            }
            goto_clicked = goto_button(ui);
        }
        ui.weak(format!("· the {} stage", track.stage_kind()));
        match (track.origin, point_id) {
            (None, _) => {
                ui.weak("· new");
            }
            // The point is gone from this version: say which it was.
            (Some(origin), None) => {
                ui.weak(format!("· from point {}", origin.point));
            }
            (Some(_), Some(_)) => {}
        }
        // An evaluation can turn rows in and out, and the toolbar is below.
        let rows = track.observations.len();
        let most = zeros(rows);
        held_label(
            ui,
            &format!("{kept} kept · {out} out · {pinned} pinned"),
            &format!("{most} kept · {most} out · {most} pinned"),
        );
        if let Some(summary) = summary {
            show_summary(ui, summary, Some(rows));
        }
    });
    goto_clicked
}

/// The header in Viewed mode: the point's colour, its ID with the copy and
/// go-to buttons, its homogeneous coordinates with their own copy button, and
/// its summary. Returns whether the go-to button was clicked.
fn show_viewed_header(ui: &mut egui::Ui, point_id: &str, summary: Option<&HeaderSummary>) -> bool {
    use crate::track_view::header_buttons::{copy_button, goto_button};
    let point = summary.and_then(|summary| summary.point.as_ref());
    let mut goto_clicked = false;
    ui.horizontal_wrapped(|ui| {
        if let Some(point) = point {
            let [r, g, b] = point.color;
            let (rect, swatch) =
                ui.allocate_exact_size(egui::vec2(16.0, 16.0), egui::Sense::hover());
            ui.painter()
                .rect_filled(rect, 2.0, egui::Color32::from_rgb(r, g, b));
            ui.painter().rect_stroke(
                rect,
                2.0,
                egui::Stroke::new(1.0_f32, ui.visuals().weak_text_color()),
                egui::StrokeKind::Outside,
            );
            swatch.on_hover_text(format!("rgb({r}, {g}, {b})"));
            if point.w == 0.0 {
                crate::track_view::infinity_mark(ui);
            }
        }
        ui.label(egui::RichText::new(point_id).monospace().strong());
        if copy_button(ui, "Copy Point ID") {
            ui.ctx().copy_text(point_id.to_string());
        }
        // Beside Copy, because these are the two halves of one round trip:
        // copy an ID out of this header, paste it back into the dialog this
        // button opens -- here, or in another session entirely.
        goto_clicked = goto_button(ui);
        if let Some(point) = point {
            ui.label("|");
            // Homogeneous, because `w` is the whole difference between a
            // position and a direction: it is `1` for a finite point and `0`
            // for one at infinity, whose `position` is then a unit direction
            // rather than a place.
            let coords = format!(
                "{:.3}, {:.3}, {:.3}, {:.0}",
                point.position.x, point.position.y, point.position.z, point.w
            );
            ui.label(format!("xyzw: ({coords})"));
            if copy_button(ui, "Copy coordinates") {
                ui.ctx().copy_text(coords);
            }
        }
        if let Some(summary) = summary {
            show_summary(ui, summary, None);
        }
    });
    goto_clicked
}

/// The summary's readings, each after a `|`: the error, the track's length,
/// `at infinity` for a direction, and the three triangulation diagnostics,
/// each left out where it is not defined.
///
/// `held` is a bench track's row count, and `None` for the viewed track, whose
/// readings are its point's and which no evaluation changes. With it every
/// reading keeps the width of a large value, and a finite track's undefined
/// diagnostic its empty place, so that an evaluation which changes them does
/// not re-wrap the header and move the toolbar under it.
fn show_summary(ui: &mut egui::Ui, summary: &HeaderSummary, held: Option<usize>) {
    let reading = |ui: &mut egui::Ui, text: Option<String>, widest: String| match (text, held) {
        (Some(text), None) => {
            ui.label("|");
            ui.label(text);
        }
        (Some(text), Some(_)) => {
            held_label(ui, "|", "|");
            held_label(ui, &text, &widest);
        }
        (None, Some(_)) if !summary.at_infinity => {
            for text in ["|", &widest] {
                let size = body_size(ui, text);
                fixed_slot(ui, size);
            }
        }
        (None, _) => {}
    };
    let error = match summary.error_px {
        Some(px) if px.is_finite() => format!("error: {px:.2}px"),
        _ => "error: -".to_string(),
    };
    reading(ui, Some(error), "error: 000.00px".to_string());
    let most = zeros(held.unwrap_or(0));
    let length = format!("track: {} obs", summary.track_length);
    reading(ui, Some(length), format!("track: {most} obs"));
    // Said in words as well as in `w`, because the rest of this row is about
    // a point that has a place and this one does not: the lines that would
    // say where it is are absent rather than zero, and a reader is owed the
    // reason.
    if summary.at_infinity {
        ui.label("|");
        ui.label(egui::RichText::new("at infinity").color(ui.visuals().warn_fg_color));
    }
    let angle = (summary.max_angle_deg > 0.0)
        .then(|| format!("max pair angle: {:.1}°", summary.max_angle_deg));
    reading(ui, angle, "max pair angle: 000.0°".to_string());
    // Complementary to the max angle: scale-free, and correct in the
    // near-infinity regime.
    let depth = summary
        .depth_z
        .is_finite()
        .then(|| format!("depth z: {:.1}", summary.depth_z));
    reading(ui, depth, "depth z: 00000.0".to_string());
    let condition = summary
        .condition
        .is_finite()
        .then(|| format!("cond: {:.0}", summary.condition));
    reading(ui, condition, "cond: 00000".to_string());
}

/// As many zeros as `count` has digits: the widest a count up to it is drawn.
fn zeros(count: usize) -> String {
    "0".repeat(count.to_string().len())
}

/// The summary of the committed point at `point`, read from the version at the
/// cursor, or `None` when it is not a live point there.
fn point_summary(edited: &EditedReconstruction, point: u32) -> Option<HeaderSummary> {
    let view = edited.point(point)?;
    let stored = view.point();
    let image_set = &edited.base.image_set;
    let images: Vec<usize> = view
        .observations()
        .iter()
        .map(|obs| obs.image_index as usize)
        .collect();
    let rays = crate::metrics::observation_rays(
        image_set,
        &stored.position,
        stored.is_at_infinity(),
        images.iter().copied(),
    );
    let (condition, depth_z) = crate::metrics::compute_point_diagnostics(image_set, &view);
    Some(HeaderSummary {
        point: Some(stored.clone()),
        error_px: Some(f64::from(stored.rms_reprojection_error)),
        track_length: images.len(),
        at_infinity: stored.is_at_infinity(),
        max_angle_deg: crate::metrics::compute_max_pairwise_angle(&rays) as f32,
        depth_z,
        condition,
    })
}

/// The summary of a bench track at the track stage, from its own position and
/// its `in` observations, or `None` at the cluster stage, which has no
/// position.
///
/// The error is the root mean square of the kept rows' measured reprojection
/// errors, since a bench track carries no stored error of its own; `None`
/// until a reading has measured one. Without a position nothing can be
/// triangulated, and the angle and the diagnostics are left undefined.
fn track_summary(recon: &SfmrReconstruction, track: &EditableTrack) -> Option<HeaderSummary> {
    let Stage::Track(payload) = &track.stage else {
        return None;
    };
    let kept: Vec<&Observation> = track
        .observations
        .iter()
        .filter(|o| o.verdict == Verdict::In)
        .collect();
    let errors: Vec<f64> = kept
        .iter()
        .filter_map(|o| o.track.as_ref()?.reprojection_error)
        .filter(|e| e.is_finite())
        .collect();
    let error_px = (!errors.is_empty())
        .then(|| (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt());
    let images = || kept.iter().map(|o| o.image as usize);
    let image_set = &recon.image_set;
    let (max_angle_deg, condition, depth_z) = match payload.position {
        Some(position) => {
            let rays = crate::metrics::observation_rays(
                image_set,
                &position,
                payload.at_infinity,
                images(),
            );
            let (condition, depth_z) = if payload.at_infinity {
                (f32::NAN, f32::NAN)
            } else {
                crate::metrics::compute_position_diagnostics(
                    image_set,
                    &position,
                    error_px.unwrap_or(1.0),
                    images(),
                )
            };
            (
                crate::metrics::compute_max_pairwise_angle(&rays) as f32,
                condition,
                depth_z,
            )
        }
        None => (0.0, f32::NAN, f32::NAN),
    };
    Some(HeaderSummary {
        point: None,
        error_px,
        track_length: kept.len(),
        at_infinity: payload.at_infinity,
        max_angle_deg,
        depth_z,
        condition,
    })
}

/// The line under the Viewed header saying how to change the track: tick
/// *Edit*, or, when the point already has an item on the bench, that the
/// tick opens that item.
fn bench_line(on_bench: Option<&str>) -> String {
    match on_bench {
        Some(label) => format!("On the bench as {label}. Tick {EDIT_LABEL} to open it."),
        None => format!("Tick {EDIT_LABEL} to work on this track."),
    }
}

/// The stage's own line under the header: at the cluster stage the reference
/// observation and whether a template has been cut, and at the track stage the
/// coordinate and the last triangulation's condition number, or the sentence
/// saying nothing has triangulated it yet.
fn show_headline(ui: &mut egui::Ui, track: &EditableTrack) {
    match &track.stage {
        sfmtool_core::bench::Stage::Cluster(payload) => {
            let line = |reference: &str, template: &str| {
                format!("Reference: observation {reference}, {template}")
            };
            let uncut = "no template cut yet";
            let template = match &payload.template {
                Some(template) => format!("template {}", template.samples.shape()[0]),
                None => uncut.to_string(),
            };
            // An evaluation cuts the template, and the toolbar is below: the
            // line keeps the height of its longest form at this width.
            let longest = line(&zeros(track.observations.len()), uncut);
            let font = egui::TextStyle::Body.resolve(ui.style());
            let color = ui.visuals().text_color();
            let held = ui
                .painter()
                .layout(longest, font, color, ui.available_width())
                .size()
                .y;
            let drawn = ui.weak(line(&payload.reference.to_string(), &template));
            let spare = held - drawn.rect.height();
            if spare > 0.0 {
                ui.add_space(spare);
            }
        }
        sfmtool_core::bench::Stage::Track(payload) => {
            // A bearing and a position are the same three numbers and different
            // statements, so the word in front of them is what tells a reader
            // which they are looking at. "at infinity" is the Viewed header's own word
            // for the same row.
            //
            // The track's own flag and not its patch's `w`: a point put on the
            // bench from a node that stores no patch frames has no patch to read
            // a `w` off, and a bearing it came from is still a bearing.
            //
            // The condition number is left off a track at infinity. It measures
            // the finite triangulation, whose failure is what put the track on
            // a bearing, so beside a bearing it reads as a fit that failed its
            // bar rather than as anything about the bearing itself.
            ui.weak(match payload.condition_number {
                Some(condition) if payload.position.is_some() && !payload.at_infinity => {
                    format!("{}, condition {condition:.1}", position_text(payload))
                }
                _ => position_text(payload),
            });
        }
    }
}

/// Where a track-stage track is: `Position (x, y, z)`, `Bearing (x, y, z), at
/// infinity`, or the sentence saying nothing has triangulated it yet. The
/// headline prints it with the condition number after it, and a recent item's
/// hover text prints it alone.
pub(crate) fn position_text(payload: &sfmtool_core::bench::TrackPayload) -> String {
    let at_infinity = payload.at_infinity;
    match payload.position {
        Some(position) => format!(
            "{} ({:.3}, {:.3}, {:.3}){}",
            if at_infinity { "Bearing" } else { "Position" },
            position.x,
            position.y,
            position.z,
            if at_infinity { ", at infinity" } else { "" },
        ),
        None => "No position: nothing has triangulated this track yet".to_string(),
    }
}

/// The track's own patch, at [`STORED_PATCH_SIZE`], left of the headline, the
/// toolbar and the boxes: at the track stage the patch bitmap (the reference
/// view's tile), which for the
/// viewed track is the point's stored patch and which a commit writes as it,
/// and at the cluster stage the template the members register onto. It carries
/// no label, since the picture says what it is. With nothing to show -- a point
/// with no stored patch, a track with no bitmap rendered yet, a cluster with no
/// template cut -- the slot is an empty frame of the same size, so the controls
/// beside it do not move when a fit or a stage change fills it. A bitmap for
/// judging is drawn dimmed ([`patch::track_patch_image`]) and its hover says it
/// is not the track's patch; a patch the next render replaces says so too.
fn show_track_patch(
    ui: &mut egui::Ui,
    texture: Option<egui::TextureId>,
    stage: StageKind,
    mode: BodyMode,
    kind: patch::BitmapKind,
) {
    let size = STORED_PATCH_SIZE;
    let (rect, response) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    match texture {
        Some(texture) => {
            ui.painter().image(
                texture,
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
            response.on_hover_text(track_patch_hover(stage, mode, kind));
        }
        None => {
            ui.painter()
                .rect_filled(rect, 2.0, ui.visuals().faint_bg_color);
            response.on_hover_text(match (stage, mode) {
                (StageKind::Track, BodyMode::Viewed) => {
                    crate::patch_pictures::NO_STORED_PATCH_HOVER
                }
                (StageKind::Track, BodyMode::Edited) => {
                    "No patch yet: fit the track to store its reference view's tile as the patch"
                }
                (StageKind::Cluster, _) => {
                    "No template yet: the cluster's first evaluation cuts one"
                }
            });
        }
    }
}

/// The hover text of the header's patch slot where it draws a picture.
fn track_patch_hover(stage: StageKind, mode: BodyMode, kind: patch::BitmapKind) -> &'static str {
    match (stage, mode, kind) {
        (StageKind::Track, BodyMode::Edited, patch::BitmapKind::Judging) => {
            "A bitmap for judging, drawn dimmed: not the track's patch. The rows that are \
             in give no patch (fewer than two carry a keypoint, or the reference-view rule \
             finds none of them eligible), so it was rendered from the rows with a \
             keypoint, in or out, only for the bars to score the rows against. No row is \
             its reference and a commit does not write it; the first evaluation whose rows \
             that are in give a patch renders the track's patch"
        }
        (StageKind::Track, BodyMode::Edited, patch::BitmapKind::Pending) => {
            "The track's patch, kept until the next render replaces it: the reference's row \
             is unpinned and the reference-view rule picks another row, so no row is scored \
             against it. A commit before that render writes it as the point's stored patch"
        }
        (StageKind::Track, BodyMode::Viewed, _) => crate::patch_pictures::STORED_PATCH_HOVER,
        (StageKind::Track, BodyMode::Edited, patch::BitmapKind::Patch) => {
            "The track's patch: the render of its reference observation, the row marked in \
             the Reference column, or, where an older file stores none, a mean of its \
             views; a commit writes it as the point's stored patch"
        }
        (StageKind::Cluster, _, _) => "The cluster's template, which every member registers onto",
    }
}

/// The *Split off* entry's text for `count` selected rows: `Split off 1 row`,
/// `Split off 3 rows`.
fn split_entry_text(count: usize) -> String {
    format!(
        "Split off {count} {}",
        if count == 1 { "row" } else { "rows" }
    )
}

/// Why *Split off selected rows* cannot run, or `None`.
fn split_refusal(selected: &[usize], track: &EditableTrack) -> Option<String> {
    match selected.len() {
        0 => Some("No rows are selected: click a row, or Ctrl-click several.".to_string()),
        n if n == track.observations.len() => {
            Some("Every row is selected, which would leave one track rather than two.".to_string())
        }
        _ => None,
    }
}

/// What each of the two photometric entries is greyed with, or `None` where
/// the step can run.
pub(super) struct PhotometricRefusals {
    /// *Fit*.
    pub(super) fit: Option<String>,
    /// The *Stage* toggle, for the stage it would move to.
    pub(super) stage: Option<String>,
    /// The two normal steps and their settings dialog, which share their
    /// refusals.
    pub(super) normal: Option<String>,
}

/// The sentence each of the two photometric entries is greyed with.
///
/// The busy refusal first, and then core's **own** half of that step's
/// validation -- the half that reads no photograph
/// ([`sfmtool_core::bench::fit_preconditions`],
/// [`sfmtool_core::bench::set_stage_preconditions`]). Asking them here is what
/// keeps a button that cannot work from starting a task whose only act would be
/// to decode a dozen photographs and fail for a reason the track already knew,
/// and it is why the button and the step cannot disagree about what is missing.
///
/// Split out of [`TrackBody::show_toolbar`] so the rule can be read without a
/// frame to draw it in.
pub(super) fn photometric_refusals(
    busy: Option<&str>,
    track: &EditableTrack,
    next: StageKind,
) -> PhotometricRefusals {
    let refused = |why: Option<String>| busy.map(str::to_string).or(why);
    PhotometricRefusals {
        fit: refused(
            sfmtool_core::bench::fit_preconditions(track)
                .err()
                .map(|why| why.to_string()),
        ),
        stage: refused(
            sfmtool_core::bench::set_stage_preconditions(track, next)
                .err()
                .map(|why| why.to_string()),
        ),
        normal: crate::bench::normal_refusal(busy, track),
    }
}

/// One toolbar entry: enabled, or greyed with the sentence saying what is
/// missing, in the style of the Image Detail menu entries.
fn entry(ui: &mut egui::Ui, text: &str, refusal: Option<String>, hint: &str) -> bool {
    let button = egui::Button::new(text);
    match refusal {
        None => ui.add(button).on_hover_text(hint).clicked(),
        Some(why) => {
            ui.add_enabled(false, button).on_disabled_hover_text(why);
            false
        }
    }
}

/// The two bullets the crop's hover view adds under its picture: the pixel the
/// observation sits at, and its feature index, or `None` for an observation
/// nothing has placed.
///
/// The feature index is the `.sift` feature the observation is: named by a
/// row put on by index, or, for a row read from the point the track came
/// from, looked up in that point's observation of the same image. A
/// reconstruction that stores its keypoints itself has no `.sift` feature
/// behind them, and the index given is then the observation's place in the
/// point's track. `origin` is that point, followed to the version `edited`
/// holds.
fn crop_caption(
    edited: &EditedReconstruction,
    origin: Option<u32>,
    row: &Observation,
) -> Option<String> {
    let pixel = crate::bench::observation_site(row)?.pixel;
    let feature = match row.provenance {
        Provenance::Descriptor { feature } => format!("Index: feature {feature} of its .sift file"),
        Provenance::Origin => {
            let found = origin.and_then(|point| {
                let view = edited.point(point)?;
                let k = view
                    .observations()
                    .iter()
                    .position(|obs| obs.image_index == row.image)?;
                Some((view.feature_indexes().map(|f| f[k]), k))
            });
            match found {
                Some((Some(feature), _)) => format!("Index: feature {feature} of its .sift file"),
                Some((None, k)) => format!("Index: observation {k} of the point"),
                None => "No feature index: the point it was read from is not in this version"
                    .to_string(),
            }
        }
        Provenance::Search { .. } => "No feature index: a descriptor search placed it".to_string(),
        Provenance::Sweep => "No feature index: the view sweep placed it".to_string(),
        Provenance::Pixel => "No feature index: it was placed by hand".to_string(),
        Provenance::Point { point } => {
            format!("No feature index: it was taken from point {point}")
        }
    };
    Some(format!(
        "\u{2022} At pixel ({:.1}, {:.1})\n\u{2022} {feature}",
        pixel[0], pixel[1]
    ))
}

/// The word a provenance shows in the *From* column.
fn provenance_text(provenance: Provenance) -> String {
    match provenance {
        Provenance::Origin => "origin".to_string(),
        Provenance::Descriptor { feature } => format!("feature {feature}"),
        Provenance::Search { inliers } => format!("search ({inliers})"),
        Provenance::Sweep => "sweep".to_string(),
        Provenance::Pixel => "pixel".to_string(),
        Provenance::Point { point } => format!("point {point}"),
    }
}

/// The measurements one observation shows at `stage`, as the table prints them:
/// ZNCC, seed shift, the reprojection error over the ray angle, the ZNCC
/// self-similarity radius, status.
///
/// The two distances are two questions and get two columns. **Seed shift** is
/// how far the correlation peak sits from the observation itself -- the
/// sighting's own evidence, and what the `max shift px` bar paints on. **Proj.
/// offset** is how far the observation sits from the point's projection, which
/// is a statement about the *point*: a mis-triangulated track shows a column of
/// large offsets beside a column of zero shifts, and one number could not say
/// that. The cluster stage has one of them -- the drift from its seed -- and
/// prints `-` for the other.
///
/// The cells follow where the track's evaluation stands. Current, they are the
/// numbers the track carries. While an evaluation of new inputs is on its way
/// the numbers are the last evaluation's, which the table greys, and the status
/// cell says the row is being evaluated. A track that has no evaluation of its
/// inputs and will not get one prints no number at all.
fn measurements(
    observation: &Observation,
    stage: StageKind,
    evaluation: &Evaluation,
) -> [String; 5] {
    match evaluation {
        Evaluation::Current => measured(observation, stage),
        Evaluation::Evaluating => {
            let mut cells = measured(observation, stage);
            cells[4] = EVALUATING_LABEL.to_string();
            cells
        }
        Evaluation::Refused(_) | Evaluation::Failed(_) => {
            let mut cells: [String; 5] = Default::default();
            cells[..4].fill("-".to_string());
            cells[4] = NOT_EVALUATED.to_string();
            cells
        }
    }
}

/// A reprojection error as its table cell prints it: in pixels over the
/// same residual as an angle in degrees, each to two decimals (`0.65 px` over
/// `0.08°`). `-` stands for a reading that is not there, as [`zncc_text`] has
/// it.
fn projection_error_text(px: Option<f64>, deg: Option<f64>) -> String {
    let px = px.map_or_else(
        || "-".to_string(),
        |v| finite_or_nan(v, |v| format!("{v:.2} px")),
    );
    let deg = deg.map_or_else(
        || "-".to_string(),
        |v| finite_or_nan(v, |v| format!("{v:.2}\u{b0}")),
    );
    if px == "-" && deg == "-" {
        return "-".to_string();
    }
    format!("{px}\n{deg}")
}

/// The cells of [`measurements`] for the numbers the track carries.
fn measured(observation: &Observation, stage: StageKind) -> [String; 5] {
    let px = |value: Option<f64>| match value {
        Some(v) if v.is_finite() => format!("{v:.2} px"),
        Some(_) => "NaN".to_string(),
        None => "-".to_string(),
    };
    match stage {
        StageKind::Cluster => {
            let m = observation.cluster.as_ref();
            [
                zncc_text(m.and_then(|m| m.zncc), m.and_then(|m| m.zncc_middle)),
                px(m.and_then(|m| m.shift_px)),
                "-".to_string(),
                self_similarity_text(
                    m.and_then(|m| m.zncc_self_similarity_radius),
                    m.and_then(|m| m.zncc_self_similarity_radius_middle),
                ),
                m.and_then(|m| m.status)
                    .map_or_else(|| "not evaluated".to_string(), |s| format!("{s:?}")),
            ]
        }
        StageKind::Track => {
            let m = observation.track.as_ref();
            [
                track_zncc_text(m),
                px(m.and_then(|m| m.seed_shift_px)),
                // One column for the reprojection error: in px to the
                // triangulated point, or before there is one to the patch's
                // centre, which is kept on the point once it exists, so the
                // two are one number wherever both are measured; then the same
                // residual in degrees.
                projection_error_text(
                    m.and_then(|m| m.reprojection_error.or(m.projection_offset_px)),
                    m.and_then(|m| m.ray_angle_deg),
                ),
                self_similarity_text(
                    m.and_then(|m| m.zncc_self_similarity_radius),
                    m.and_then(|m| m.zncc_self_similarity_radius_middle),
                ),
                // A row the localizer could not read, or that has no score
                // against the bitmap, says why, in the evaluation's own
                // sentence (`reason`): the localizer's refusal where there was
                // one, whether or not the row has a score, and otherwise why
                // there is no score. An evaluation drops nothing, so a missing
                // reading always has one of those answers behind it, and a row
                // that has never been read says that instead. "localized" is
                // the localizer's reading (`seed_shift_px`), not the score.
                //
                // The walk comes first among the answers a scored row can give:
                // it says the sighting did *not* move where the correlation
                // wanted it, which is the one thing about the row a person
                // reading "localized" would get wrong.
                // With the score against the bitmap the walk would have bought
                // where there is one; *Accept walk*'s hover sets it beside the
                // row's own score at the seed.
                match m {
                    Some(m) if m.walked_px.is_some() => format!(
                        "walked {:.0} grid px{}, kept at seed",
                        m.walked_px.expect("just matched"),
                        match m.walked_blur_matched_zncc {
                            Some(z) if z.is_finite() => format!(
                                " (ZNCC {} there)",
                                zncc_sentence(Some(z), m.walked_blur_matched_zncc_middle)
                            ),
                            _ => String::new(),
                        }
                    ),
                    // A row the step through the surface held at its reach
                    // is placed and read there; the status says it moved no
                    // further than the reach.
                    Some(m) if m.clamped_at_reach && m.reason.is_none() => {
                        "moved to the reach of the step through its surface".to_string()
                    }
                    Some(m) => match m.reason {
                        Some(reason) => reason.to_string(),
                        None if m.seed_shift_px.is_some() || m.blur_matched_zncc.is_some() => {
                            "localized".to_string()
                        }
                        None => "not evaluated".to_string(),
                    },
                    None => "not evaluated".to_string(),
                },
            ]
        }
    }
}
