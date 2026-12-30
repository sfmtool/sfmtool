// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Shared application state.

use egui_dock::DockState;

use crate::action_log::{ActionLog, Kind};
use crate::annotations::AnnotationRef;
use crate::click::Click;
use crate::dock::Tab;
use crate::goto_point::{self, GotoPointDialog};
use crate::image_detail::{Look, ViewGeometry};
use crate::layout::Layout;
use crate::measurements::{EndpointSide, MeasurementRef};
use crate::scene::{node_by_id, unique_label, CameraRef, ImageRef, PointRef, ReconId, SceneNode};
use crate::scene_renderer::{
    DEFAULT_FRUSTUM_SIZE_MULTIPLIER, DEFAULT_LENGTH_SCALE_MULTIPLIER,
    DEFAULT_TARGET_FOG_MULTIPLIER, DEFAULT_TARGET_SIZE_MULTIPLIER,
};
#[cfg(test)]
use sfmtool_core::camera::image::ImageU8Pyramid;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::progress::Progress;
use sfmtool_core::progress_note;
use sfmtool_core::{ReconstructionError, SfmrReconstruction};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

pub(crate) mod edits;
pub(crate) mod open;
#[cfg(test)]
pub(crate) use photograph_requests::TaskQueue;
pub(crate) use photograph_requests::{
    display_layout, display_level, display_tiles, prefetch_level, prefetch_tiles, read_peeked,
    read_peeked_without_asking, DisplayLayout, DisplayLevel, DisplayTile, PeekedRead,
    PhotographRequests, PhotographSource, BUILDING_MIPMAP_LABEL, UNREADABLE_PHOTOGRAPH,
};
pub(crate) mod build_mipmaps;
mod observation_xy;
mod ops;
mod photograph_requests;
mod save;
pub(crate) mod thumbnail_fills;

pub(crate) use observation_xy::{cache_track_sift, observation_xy};

/// The window title with no file loaded, and the start of every other title.
pub(crate) const WINDOW_TITLE_BASE: &str = "SfM Explorer";

/// Which overlay to draw on the image detail panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum OverlayMode {
    /// No feature overlay — clean image only.
    #[default]
    None,
    /// SIFT keypoint ellipses + center dots.
    Features,
    /// Colored circles by reprojection error.
    ReprojError,
    /// Colored circles by track length (observation count).
    TrackLength,
    /// Colored circles by the max pairwise angle (degrees) between
    /// world-space rays from observing cameras to the 3D point, i.e. the
    /// track's widest triangulation baseline. High = well-triangulated,
    /// low = unreliable.
    MaxTrackAngle,
    /// Colored circles by the inverse-depth z-score (`depth / σ_depth`) of the
    /// 3D point's triangulation. High = depth well-resolved, low = depth
    /// statistically indistinguishable from infinity. Unlike the max angle this
    /// is scale-free and does not inflate with view count, so it stays right in
    /// the distant / near-infinity regime.
    DepthReliability,
    /// Colored circles by the condition number of the triangulation's normal
    /// matrix (log scale). Low = well-conditioned depth, high = ill-conditioned
    /// / near-degenerate. A cheap geometric proxy that scales with track length.
    ConditionNumber,
}

impl OverlayMode {
    pub(crate) const ALL: [OverlayMode; 7] = [
        OverlayMode::None,
        OverlayMode::Features,
        OverlayMode::ReprojError,
        OverlayMode::TrackLength,
        OverlayMode::MaxTrackAngle,
        OverlayMode::DepthReliability,
        OverlayMode::ConditionNumber,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            OverlayMode::None => "None",
            OverlayMode::Features => "Features",
            OverlayMode::ReprojError => "Reproj Error",
            OverlayMode::TrackLength => "Track Length",
            OverlayMode::MaxTrackAngle => "Max Track Angle",
            OverlayMode::DepthReliability => "Depth Reliability",
            OverlayMode::ConditionNumber => "Condition Number",
        }
    }

    /// The mode's name on the wire: its variant, snake-cased.
    ///
    /// The variant and not [`OverlayMode::label`], for the reason the panel
    /// names on the wire are the layout file's: `Reproj Error` is display text
    /// with a space in it, and the MCP surface spells a thing the GUI has only
    /// as a label with the code's own word (`specs/gui/mcp-server.md` § "Where
    /// the GUI has no word, the code's word wins").
    ///
    /// The wire is the MCP surface's, which is a Cargo feature, so in a
    /// `--no-default-features` build nothing calls this trio — a property of
    /// that build rather than a loose end here, as in [`crate::action_log`].
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            OverlayMode::None => "none",
            OverlayMode::Features => "features",
            OverlayMode::ReprojError => "reproj_error",
            OverlayMode::TrackLength => "track_length",
            OverlayMode::MaxTrackAngle => "max_track_angle",
            OverlayMode::DepthReliability => "depth_reliability",
            OverlayMode::ConditionNumber => "condition_number",
        }
    }

    /// The mode `name` spells, or `None`. Exact: `"Features"` is not a mode.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn from_wire_name(name: &str) -> Option<OverlayMode> {
        OverlayMode::ALL
            .into_iter()
            .find(|mode| mode.wire_name() == name)
    }

    /// Every mode name, as an error message lists them.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn all_wire_names() -> String {
        OverlayMode::ALL
            .iter()
            .map(|mode| mode.wire_name())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Scene-level state of the intrinsics overlay layer, drawn on the Image
/// Detail panel independently of [`FeatureDisplaySettings::overlay_mode`].
///
/// A **layer**, not an eighth [`OverlayMode`]: the questions worth asking about
/// a lens are the joint ones — do the keypoints crowd the distorted rim, is the
/// reprojection-error heatmap hot precisely where the displacement field is
/// largest — and an exclusive mode turns each of those into flipping back and
/// forth from memory. So the layer composes with whichever feature mode is
/// active, including [`OverlayMode::None`], and its state lives here rather
/// than in [`FeatureDisplaySettings`], whose name and contents are about
/// *feature* display. See `specs/gui/camera-intrinsics.md` § "Image Detail:
/// the Intrinsics overlay layer".
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct IntrinsicsDisplaySettings {
    /// Draw the layer at all. On by default: the layer is the reference
    /// frame the features sit in, and the first look at a photograph in this
    /// panel is a diagnostic one — where the principal point is, how the lens
    /// bends the rim — whether a human or an agent (via `screenshot`) is
    /// looking. `I` turns it off in one keystroke for the clean view.
    pub(crate) enabled: bool,
    /// Draw the angular axes through the principal point.
    pub(crate) axes: bool,
    /// Draw iso-angle rings at the same angular ladder as the axis ticks.
    pub(crate) rings: bool,
    /// Draw the distortion displacement field. Ignored when the model has no
    /// distortion.
    pub(crate) distortion: bool,
    /// Displacement arrow exaggeration. `None` = auto.
    pub(crate) distortion_scale: Option<f32>,
    /// Grid density of the arrow field, arrows across the image width.
    pub(crate) grid_cols: usize,
    /// Which field the arrows draw. Selected automatically while a camera
    /// model proposal is open and restored afterwards
    /// ([`AppState::sync_proposal_field`]).
    pub(crate) field: FieldMode,
    /// Draw the axes and rings through the current camera while a proposal
    /// is open on the image's camera, rather than through the proposed one.
    pub(crate) axes_on_current_model: bool,
}

impl Default for IntrinsicsDisplaySettings {
    fn default() -> Self {
        Self {
            enabled: true,
            axes: true,
            rings: false,
            distortion: true,
            distortion_scale: None,
            grid_cols: 16,
            field: FieldMode::Distortion,
            axes_on_current_model: false,
        }
    }
}

/// The field the intrinsics layer's arrows draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum FieldMode {
    /// The lens's displacement from its family's ideal map.
    #[default]
    Distortion,
    /// How far the open camera model proposal moves each ray's pixel, with
    /// the proposed camera's rings past the current camera's trusted bound and
    /// the observation layer. Drawn only while a proposal with a fitted camera
    /// is open on the image's camera; the distortion field otherwise.
    ChangeToProposed,
}

impl FieldMode {
    /// Both modes, in the order the gear popup offers them.
    pub(crate) const ALL: [FieldMode; 2] = [FieldMode::Distortion, FieldMode::ChangeToProposed];

    /// The popup's label, and the Action Log's word for the mode.
    pub(crate) fn label(self) -> &'static str {
        match self {
            FieldMode::Distortion => "Distortion",
            FieldMode::ChangeToProposed => "Change to proposed",
        }
    }

    /// The name the wire uses.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            FieldMode::Distortion => "distortion",
            FieldMode::ChangeToProposed => "change_to_proposed",
        }
    }

    /// The mode a wire name names, or `None`.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn from_wire_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.wire_name() == name)
    }
}

impl IntrinsicsDisplaySettings {
    /// The exaggerations the auto scale chooses among, and the settings popup
    /// offers by hand.
    pub(crate) const SCALE_LADDER: [f32; 7] = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0];

    /// The grid densities the settings popup offers.
    pub(crate) const GRID_LADDER: [usize; 5] = [8, 12, 16, 24, 32];
}

/// Scene-level settings controlling which features are displayed and how.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FeatureDisplaySettings {
    /// Which overlay mode is active.
    pub(crate) overlay_mode: OverlayMode,
    /// Maximum number of features to display per image. None = unlimited.
    /// Since features are sorted by decreasing size, this shows the N largest.
    pub(crate) max_features: Option<usize>,
    /// Minimum feature size threshold in pixels. None = no threshold.
    pub(crate) min_feature_size: Option<f32>,
    /// Maximum feature size threshold in pixels. None = no threshold.
    pub(crate) max_feature_size: Option<f32>,
    /// Drag value for the min size slider (persists when checkbox is unchecked).
    pub(crate) min_feature_size_value: f32,
    /// Drag value for the max size slider (persists when checkbox is unchecked).
    pub(crate) max_feature_size_value: f32,
    /// If true, only show features that have an associated 3D point.
    pub(crate) tracked_only: bool,
    /// Whether the panel draws every stored measurement of the reconstruction
    /// with an endpoint in the image shown, rather than only the selected one
    /// and the focused measurement item: the toolbar's **Show all
    /// measurements** checkbox. Off at launch.
    pub(crate) show_all_measurements: bool,
    /// Whether the panel draws every stored edge of the reconstruction with a
    /// vertex in the image shown, rather than only the selected one and the
    /// focused edge item: the toolbar's **Show all edges** checkbox. Off at
    /// launch.
    pub(crate) show_all_edges: bool,
    /// Whether each vertex of a drawn edge has its tangent's arrow and a tick
    /// toward each flagged side: the toolbar's **Edge vertex annotations**
    /// checkbox. On at launch.
    pub(crate) show_edge_vertex_annotations: bool,
}

impl Default for FeatureDisplaySettings {
    fn default() -> Self {
        Self {
            overlay_mode: OverlayMode::Features,
            max_features: None,
            min_feature_size: None,
            max_feature_size: None,
            min_feature_size_value: 0.0,
            max_feature_size_value: 50.0,
            tracked_only: true,
            show_all_measurements: false,
            show_all_edges: false,
            show_edge_vertex_annotations: true,
        }
    }
}

/// The Image Detail panel's controls as one value: the feature overlay and its
/// filters, and the intrinsics layer.
///
/// It exists to be *diffed*. Both the panel's toolbar and the MCP surface's
/// `set_image_detail_display` write straight into the two settings structs —
/// the toolbar because an `egui` widget owns the value it draws, the tool
/// because the fields are plain data — so the only way to say what a frame or
/// a call changed is to have kept a copy of what it started from. Taking that
/// copy is cheap: two small structs of plain values.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ImageDetailDisplay {
    pub(crate) feature: FeatureDisplaySettings,
    pub(crate) intrinsics: IntrinsicsDisplaySettings,
}

impl ImageDetailDisplay {
    /// Copy the two settings structs as they stand.
    pub(crate) fn snapshot(
        feature: &FeatureDisplaySettings,
        intrinsics: &IntrinsicsDisplaySettings,
    ) -> Self {
        Self {
            feature: feature.clone(),
            intrinsics: intrinsics.clone(),
        }
    }
}

/// Record what changed in the Image Detail panel's controls, one
/// [`Kind::Display`] entry per field, in the words the controls themselves use.
///
/// **Each field is its own run**, so a call that changed three of them leaves
/// three rows and only a repeat of the *same* field inside the log's window
/// folds — an agent stepping `distortion_scale` up the ladder, a human dragging
/// the size filter. See `crate::action_log::Run`.
///
/// **One function, two callers**: the dock wraps the panel's frame in it — the
/// toolbar, the gear popup and the `I` key all land in one before/after pair —
/// and `set_image_detail_display` wraps its write. That is what guarantees the
/// human's row and the agent's row for the same control read identically; a
/// second catalogue of texts in the toolbar would drift from this one. The
/// actor is the log's ambient one, so the same call needs no argument for it.
///
/// **A field that did not change records nothing.** This is a diff and not a
/// widget signal, which sidesteps the hazard `ActionLog::changed` documents:
/// there is no frame here that announces a value nobody touched, because a
/// value nobody touched is equal to the one before it.
pub(crate) fn record_image_detail_changes(
    log: &mut ActionLog,
    before: &ImageDetailDisplay,
    after: &ImageDetailDisplay,
) {
    let (was, now) = (&before.feature, &after.feature);
    if was.overlay_mode != now.overlay_mode {
        log.record_run(
            Kind::Display,
            "Overlay",
            format!("Overlay {}", now.overlay_mode.label()),
        );
    }
    if was.max_features != now.max_features {
        log.record_run(
            Kind::Display,
            "Max features",
            max_features_text(now.max_features),
        );
    }
    // The pair, not either bound alone: the toolbar's one `Min/max size:`
    // checkbox derives both from its two drag values every frame, so they are
    // one control to the person watching and one line in the log.
    if (was.min_feature_size, was.max_feature_size) != (now.min_feature_size, now.max_feature_size)
    {
        log.record_run(Kind::Display, "Feature size", feature_size_text(now));
    }
    if was.tracked_only != now.tracked_only {
        log.record_run(
            Kind::Display,
            "Tracked only",
            on_off("Tracked only", now.tracked_only),
        );
    }
    // The 3D view's HUD has a checkbox of the same name, so this one's row
    // says which view it is and folds under a run of its own.
    if was.show_all_measurements != now.show_all_measurements {
        log.record_run(
            Kind::Display,
            IMAGE_DETAIL_SHOW_ALL_MEASUREMENTS,
            on_off(
                IMAGE_DETAIL_SHOW_ALL_MEASUREMENTS,
                now.show_all_measurements,
            ),
        );
    }
    if was.show_all_edges != now.show_all_edges {
        log.record_run(
            Kind::Display,
            IMAGE_DETAIL_SHOW_ALL_EDGES,
            on_off(IMAGE_DETAIL_SHOW_ALL_EDGES, now.show_all_edges),
        );
    }
    if was.show_edge_vertex_annotations != now.show_edge_vertex_annotations {
        log.record_run(
            Kind::Display,
            IMAGE_DETAIL_EDGE_VERTEX_ANNOTATIONS,
            on_off(
                IMAGE_DETAIL_EDGE_VERTEX_ANNOTATIONS,
                now.show_edge_vertex_annotations,
            ),
        );
    }

    let (was, now) = (&before.intrinsics, &after.intrinsics);
    if was.enabled != now.enabled {
        log.record_run(
            Kind::Display,
            "Intrinsics",
            on_off("Intrinsics", now.enabled),
        );
    }
    if was.axes != now.axes {
        log.record_run(
            Kind::Display,
            "Intrinsics axes",
            on_off("Intrinsics axes", now.axes),
        );
    }
    if was.rings != now.rings {
        log.record_run(
            Kind::Display,
            "Intrinsics rings",
            on_off("Intrinsics rings", now.rings),
        );
    }
    if was.distortion != now.distortion {
        log.record_run(
            Kind::Display,
            "Intrinsics distortion",
            on_off("Intrinsics distortion", now.distortion),
        );
    }
    if was.distortion_scale != now.distortion_scale {
        log.record_run(
            Kind::Display,
            "Distortion scale",
            distortion_scale_text(now.distortion_scale),
        );
    }
    if was.grid_cols != now.grid_cols {
        log.record_run(
            Kind::Display,
            "Grid density",
            format!("Grid density {}", now.grid_cols),
        );
    }
    if was.field != now.field {
        log.record_run(
            Kind::Display,
            "Intrinsics field",
            format!("Intrinsics field {}", now.field.label()),
        );
    }
    if was.axes_on_current_model != now.axes_on_current_model {
        log.record_run(
            Kind::Display,
            "Axes on current model",
            on_off("Axes on current model", now.axes_on_current_model),
        );
    }
}

/// What Image Detail's *Show all measurements* records as, and the run it
/// folds under: the 3D view's checkbox of the same name records as its label.
pub(crate) const IMAGE_DETAIL_SHOW_ALL_MEASUREMENTS: &str = "Show all measurements in Image Detail";

/// What Image Detail's *Show all edges* records as, and the run it folds
/// under, in the form of [`IMAGE_DETAIL_SHOW_ALL_MEASUREMENTS`].
const IMAGE_DETAIL_SHOW_ALL_EDGES: &str = "Show all edges in Image Detail";

/// What Image Detail's *Edge vertex annotations* records as, and the run it
/// folds under.
const IMAGE_DETAIL_EDGE_VERTEX_ANNOTATIONS: &str = "Edge vertex annotations in Image Detail";

/// `Tracked only on`, `Intrinsics rings off` — the shape every HUD checkbox
/// records under [`Kind::Display`].
fn on_off(control: &str, on: bool) -> String {
    format!("{control} {}", if on { "on" } else { "off" })
}

/// `Max features 500`, or `Max features all` for no cap.
fn max_features_text(max_features: Option<usize>) -> String {
    match max_features {
        Some(n) => format!("Max features {n}"),
        None => "Max features all".to_string(),
    }
}

/// `Feature size 2.0–40.0 px`, or `Feature size filter off`.
///
/// A bound that is somehow set on its own falls back to the drag value beside
/// it, which is the number the toolbar would show for it.
fn feature_size_text(feature: &FeatureDisplaySettings) -> String {
    match (feature.min_feature_size, feature.max_feature_size) {
        (None, None) => "Feature size filter off".to_string(),
        (min, max) => format!(
            "Feature size {:.1}{EN_DASH}{:.1} px",
            min.unwrap_or(feature.min_feature_size_value),
            max.unwrap_or(feature.max_feature_size_value),
        ),
    }
}

/// `Distortion scale ×3`, or `Distortion scale auto`.
fn distortion_scale_text(scale: Option<f32>) -> String {
    match scale {
        Some(scale) => format!("Distortion scale {TIMES}{scale}"),
        None => "Distortion scale auto".to_string(),
    }
}

/// U+00D7 MULTIPLICATION SIGN, the `×` the gear popup's scale dropdown shows.
const TIMES: &str = "×";

/// U+2013 EN DASH, the range separator in `Feature size 2.0–40.0 px`.
const EN_DASH: &str = "–";

/// A stored measurement or a stored annotation of one loaded reconstruction:
/// what the one selection of the two holds
/// (`AppState::selected_measurement_or_annotation`). It names both kinds
/// because a measurement is not spoken of as an annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MeasurementOrAnnotationRef {
    /// A stored measurement.
    Measurement(MeasurementRef),
    /// A stored annotation.
    Annotation(AnnotationRef),
}

impl MeasurementOrAnnotationRef {
    /// The node that stores it.
    pub(crate) fn recon(self) -> ReconId {
        match self {
            Self::Measurement(measurement) => measurement.recon,
            Self::Annotation(annotation) => annotation.recon,
        }
    }
}

/// Global application state shared across all views.
pub(crate) struct AppState {
    /// The loaded reconstructions, in load order — which is also tree order in
    /// the Scene Graph panel, and the order `[` / `]` step through.
    ///
    /// `File > Open`, the demo dialog and the CLI all *append* through
    /// [`AppState::append_node`]; nodes leave one at a time through
    /// [`AppState::close_node`] or wholesale through [`AppState::close_all`].
    pub(crate) scene: Vec<SceneNode>,

    /// The reconstruction that file- and sequence-shaped UI follows (Image
    /// Browser strip, animation, `,`/`.` stepping). `Some` whenever `scene` is
    /// non-empty.
    pub(crate) selected_recon: Option<ReconId>,

    /// The node the latest selection named, set by every selection setter
    /// that names one ([`Self::select_recon`], [`Self::select_image`],
    /// [`Self::select_camera`], [`Self::select_point`]) and taken once a
    /// frame by [`crate::camera_lock::exit_implicitly_on_selection`].
    ///
    /// A record of the act rather than of where the selection stands, because
    /// the Move Camera rule is about the act: selecting something in another
    /// node than the held camera's ends the lock, however the selection got
    /// there, while a lock entered with another node already selected is left
    /// alone until the reviewer selects again.
    pub(crate) last_selected_node: Option<ReconId>,

    /// The soloed reconstruction: while `Some`, only that node is drawn.
    ///
    /// A **view mode layered over** the per-node eyes, not a bulk edit of them:
    /// `SceneNode::visible` is never written by soloing, so un-soloing restores
    /// exactly the visibility the user had — including nodes they had already
    /// hidden by hand — and an eye toggled while soloed takes effect the moment
    /// the solo ends. Mutating the eyes and restoring them later would be
    /// lossy (a hidden node soloed and un-soloed would come back visible) and
    /// would need a saved copy that any other path touching `visible` could
    /// desync. One `Option` cannot desync with anything.
    ///
    /// At most one node at a time, so soloing B while A is soloed simply moves
    /// the solo to B. Composed with the eyes by [`crate::scene::is_visible`].
    pub(crate) solo: Option<ReconId>,

    /// Currently selected image.
    ///
    /// Set only through [`AppState::select_image`], which is what keeps
    /// `selected_camera` in step with it.
    pub(crate) selected_image: Option<ImageRef>,

    /// The selected camera intrinsics, or `None`.
    ///
    /// Coupled to `selected_image`: whenever `selected_image` is `Some`, this
    /// is `Some` and names that image's camera. See
    /// [`AppState::select_camera`].
    ///
    /// **Stored, not derived.** A camera can be selected with no image
    /// selected at all — that is the whole point of picking one out of the
    /// tree — so deriving it from `selected_image` would blank it the moment
    /// the user clicked anything else. What is derived is the *constraint*
    /// between the two, and that lives in the two setters.
    pub(crate) selected_camera: Option<CameraRef>,

    /// Currently selected 3D point.
    pub(crate) selected_point: Option<PointRef>,

    /// The one selection of a stored measurement or a stored annotation: at
    /// most one of the two in the whole viewer, inside the selected
    /// reconstruction. Read through [`AppState::selected_measurement`] and
    /// [`AppState::selected_annotation`]. Set through
    /// [`AppState::select_measurement`] and [`AppState::select_annotation`],
    /// each of which replaces a selection of the other kind and selects
    /// nothing else, and kept on its row across a version that still holds
    /// the row ([`AppState::prune_measurement_selection`],
    /// [`AppState::prune_annotation_selection`]).
    pub(crate) selected_measurement_or_annotation: Option<MeasurementOrAnnotationRef>,

    /// The selected endpoint of the selected measurement or of the focused
    /// measurement item, when one is; never set while an annotation is
    /// selected. Set through [`AppState::select_endpoint`] and
    /// `select_item_endpoint`; cleared when another measurement or an
    /// annotation is selected and when the image selection moves to another
    /// image.
    pub(crate) selected_endpoint: Option<EndpointSide>,

    /// Where the Image Detail panel is being asked to look: the image, and the
    /// request in that image's own source coordinates.
    ///
    /// Set beside the image selection by the gestures that name a *feature*
    /// rather than a photograph (a row click in either mode of Track View),
    /// and by the wire's `set_image_detail_view`; taken by the dock on
    /// the frame the Image Detail panel shows that image. It lives here, with
    /// the selection, so that every caller asks for one thing through one path
    /// rather than each teaching the detail panel its own way to scroll.
    ///
    /// Every other way of selecting an image leaves it `None`, because
    /// [`AppState::select_image`] clears it: a selection carries a look only
    /// when the gesture that made it named a place.
    pub(crate) look: Option<(ImageRef, Look)>,

    /// What the Image Detail panel was looking at on the last frame it drew an
    /// image, as that panel published it.
    ///
    /// Written by the dock from `ImageDetailResponse::view` and read by the
    /// wire's `get_image_detail_view` / `set_image_detail_view`, which have no
    /// other way to know how big the panel's body is or what fit means in it.
    /// `None` before the panel has drawn an image at all -- a fresh session, a
    /// closed panel -- which `get_image_detail_view` reports as nulls and
    /// `set_image_detail_view` waits for, because a view arithmetic with no
    /// frame to do it in would be a guess.
    pub(crate) image_detail_view: Option<ViewGeometry>,

    /// The level that frame drew the photograph at and how many of its visible
    /// tiles were not drawn at that level yet, published with
    /// [`Self::image_detail_view`] and read by `get_image_detail_view`; `None`
    /// when that frame drew no tile, its panel having no visible part of the
    /// image. Read only while [`Self::image_detail_view`] is `Some`.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) image_detail_tiles: Option<crate::image_detail::DrawnTiles>,

    /// The dock rectangle the panel's body was laid out in when
    /// [`Self::image_detail_view`] was published.
    ///
    /// **The geometry alone cannot say whether it is still current.** The panel
    /// measures its own body and nothing invalidates that measurement, so a dock
    /// that has been re-split or a window that has been resized since leaves the
    /// last reading describing a panel that no longer exists -- and a view tool
    /// answering from it reports a panel size the very next frame contradicts.
    /// The leaf's rectangle is the one quantity a caller can compare against the
    /// dock as it stands now, so it is kept beside the reading and
    /// `set_image_detail_view` defers to the frame that draws whenever the two
    /// disagree.
    pub(crate) image_detail_view_layout: Option<egui::Rect>,

    /// How many frames have published [`Self::image_detail_view`].
    ///
    /// What a deferred view request waits on: "the panel has drawn that
    /// photograph" is not enough, because it may have drawn it before the call
    /// and before the layout moved. A reply is owed a publication that is
    /// **newer** than the call, and this counts them.
    pub(crate) image_detail_view_serial: u64,

    /// Transient hover state: the image under the pointer, in whichever panel
    /// has it. Written by [`Self::own_hover`], and cleared by
    /// [`Self::forget_unowned_hover`] once the pointer is in no panel that
    /// produces a hover. Which panels write and read the two hover fields is
    /// in `specs/gui/cross-panel-hover.md`.
    pub(crate) hovered_image: Option<ImageRef>,

    /// Transient hover state: the 3D point under the pointer, written and
    /// cleared as [`Self::hovered_image`] is.
    pub(crate) hovered_point: Option<PointRef>,

    /// Whether a panel has owned the hover in this frame's dock pass
    /// ([`Self::own_hover`], [`Self::keep_hover`]). Read and reset by
    /// [`Self::forget_unowned_hover`] after the dock's panels have drawn.
    hover_owned: bool,

    /// Feature overlay display settings (shared across images).
    pub(crate) feature_display: FeatureDisplaySettings,

    /// Intrinsics overlay layer settings (shared across images). A sibling of
    /// `feature_display`, not part of it: the two layers compose rather than
    /// excluding one another.
    pub(crate) intrinsics_display: IntrinsicsDisplaySettings,

    /// Whether to show 3D points: the master switch over every node's points,
    /// in whichever `PointStyle` each node draws them.
    pub(crate) show_points: bool,

    /// Whether to show camera frustums.
    pub(crate) show_camera_images: bool,

    /// Whether to show the ground plane grid.
    pub(crate) show_grid: bool,

    /// Global opacity multiplier for patch surfel color. At 0 the patch pass
    /// is skipped and every point a node would draw as a patch is drawn as a
    /// dot instead.
    pub(crate) patch_opacity: f32,

    /// Log2 multiplier on the stored patch half-extents, mirroring
    /// `point_size_log2`. Actual multiplier = 2^patch_size_log2.
    pub(crate) patch_size_log2: f32,

    /// Coverage cutoff on the patch bitmap alpha (per-pixel cross-view
    /// confidence): fragments below this are discarded so ragged patch edges
    /// drop out. Defaults to `0.0` — render every texel opaque, discarding
    /// nothing — since the alpha look reads better fully filled; raise it to
    /// carve ragged edges away.
    pub(crate) patch_alpha_cutoff: f32,

    /// The HUD's *Colour Correction* box: draw each patch whose bitmap is the
    /// render of one calibrated photograph in the reconstruction's common
    /// colour space, as its own camera would store it, rather than in that
    /// photograph's own colours. Off by default, as Track View's box of the
    /// same name is, since it changes how every patch looks. See
    /// `specs/gui/patch-rendering.md` § "Colour Correction".
    pub(crate) patch_colour_correction: bool,

    /// The HUD's *View Direction* box: draw each patch at the brightness its
    /// point's view-direction term gives for the direction the 3D camera sees
    /// it from, rather than the one its bitmap holds. Off by default, since it
    /// draws a prediction in place of the stored colours. See
    /// `specs/gui/patch-rendering.md` § "View Direction".
    pub(crate) patch_view_direction: bool,

    /// Every action taken in this session, by whoever took it.
    ///
    /// A field of the state rather than a panel's own, so that every method
    /// here which owns a change also owns the record of it — and so the
    /// viewport status line can be a one-row window onto the log
    /// ([`AppState::status_message`]) instead of a second piece of state that
    /// can disagree with it. See [`crate::action_log`].
    pub(crate) action_log: ActionLog,

    /// Log2 multiplier on the auto-computed point size.
    /// 0.0 = use auto size, positive = larger, negative = smaller.
    /// Actual multiplier = 2^point_size_log2.
    pub(crate) point_size_log2: f32,

    /// Whether to draw points at infinity (`w = 0`). Independent of
    /// `show_points`, because a skyline of directions is often exactly the part
    /// of a reconstruction you want to look at without — or only without.
    pub(crate) show_points_at_infinity: bool,

    /// Whether the orbit target's indicator is drawn all the time, rather than
    /// only while Alt is held and for a moment after the target moves: the
    /// HUD's **Target indicator** checkbox. Off at launch.
    pub(crate) show_target_indicator: bool,

    /// Whether the 3D view draws every stored measurement of every visible
    /// reconstruction, rather than only the selected one and the focused
    /// measurement item: the HUD's **Show all measurements** checkbox. Off at
    /// launch. Image Detail has its own, in [`FeatureDisplaySettings`].
    pub(crate) show_all_measurements: bool,

    /// Whether each step on a measurement item or an annotation item is
    /// committed with it, as one version: Annotation View's **Auto-Commit**
    /// checkbox, and the wire's `set_measurement_auto_commit`. On at launch,
    /// and kept for the session only, as the other panels' checkboxes are.
    /// Changed through
    /// [`AppState::set_measurement_auto_commit`], which writes its row and
    /// commits what a tick finds uncommitted.
    pub(crate) measurement_auto_commit: bool,

    /// On-screen splat radius (pixels) for points at infinity. A direction has
    /// no distance, so infinity points are sized in pixels rather than scene
    /// units like finite points.
    pub(crate) infinity_point_px: f32,

    /// Whether the bottom-right navigation cheat sheet is painted.
    pub(crate) show_controls_help: bool,

    /// Whether the top-left scene stats include the frame rate.
    pub(crate) show_fps: bool,

    /// Whether the viewport status line shows an entry an agent took over
    /// MCP: the HUD's **MCP status line** checkbox. On at launch. Off, the
    /// line is empty while the newest entry it would show is an agent's, so a
    /// screenshot an agent takes does not carry the agent's own calls; an
    /// entry a person took still shows. See [`AppState::status_message`].
    pub(crate) show_mcp_status_line: bool,

    /// EDL line thickness in pixels. Controls how far the neighbor samples
    /// reach, which determines the width of depth-discontinuity edges.
    pub(crate) edl_line_thickness: f32,

    /// Target indicator size multiplier (radius = multiplier * length_scale).
    pub(crate) target_size_multiplier: f32,

    /// Target indicator fog multiplier. The fog distance is the reversed-Z NDC
    /// depth difference `0.1 * multiplier / DEFAULT_TARGET_FOG_MULTIPLIER`.
    pub(crate) target_fog_multiplier: f32,

    /// World-space length scale. Represents characteristic scene size.
    /// Initialized to `DEFAULT_LENGTH_SCALE_MULTIPLIER * auto_point_size` on
    /// point upload, held to the HUD slider's range and decimals
    /// (`viewer_3d::display::seed_length_scale`), then independently adjustable
    /// via UI.
    pub(crate) length_scale: f32,

    /// Frustum stub depth as a fraction of `length_scale`.
    pub(crate) frustum_size_multiplier: f32,

    /// Cached SIFT feature positions and affine shapes per image.
    /// Shared by ImageDetail (for drawing features) and track ray upload
    /// (for computing true observation ray directions).
    /// Cleared when the scene changes.
    pub(crate) sift_cache: HashMap<ImageRef, CachedSiftFeatures>,

    /// What the last look for each node's SIFT index came to
    /// ([`crate::sift_index`]): the index, which a bench search queries, or that
    /// there was none. It is a cache of the look and not a state a person sets,
    /// so that a frame does not read the files again.
    ///
    /// One per node rather than one per panel: the index is of that node's
    /// images, and the panels only show which file it is.
    pub(crate) sift_indexes: HashMap<ReconId, crate::sift_index::SiftIndexSlot>,

    /// One workspace cache for each workspace directory among the loaded nodes
    /// that something has been asked of, all over [`Self::photographs`]
    /// ([`Self::workspace_cache`]). It holds the open SIFT indexes and
    /// the last cluster patches read. In a cell, since a job is made from a
    /// shared borrow of the state.
    pub(crate) workspace_caches:
        std::cell::RefCell<Vec<sfmtool_core::workspace::cache::WorkspaceCache>>,

    /// What the last look for each node's cluster patches came to
    /// ([`crate::cluster_patches`]), kept as [`Self::sift_indexes`] is.
    pub(crate) cluster_patches: HashMap<ReconId, crate::cluster_patches::ClusterPatchesSlot>,

    /// The reconstructions' photographs as tiles under a byte budget
    /// ([`PhotographCache`]), keyed by the path each is read from. Every
    /// reader of a photograph's pixels in the viewer but the display
    /// thumbnails of in-core photographs goes through it: the panels through
    /// [`Self::photograph_requests`], which decode nothing on the GUI thread,
    /// and the background jobs through a clone of the [`Arc`] they carry (a
    /// step's is in its [`crate::state::edits::ViewSources`]), which they
    /// decode into, leaving what they decoded for the next job and the panels
    /// (`specs/core/camera/photograph-cache.md` § "In the viewer").
    ///
    /// Keyed by path rather than by [`ImageRef`], so an edit that renumbers a
    /// node's images leaves its photographs where they are, and two nodes over
    /// one workspace share them. Closing a node or the whole scene does **not**
    /// clear it: reopening the same file then reuses the tiles still kept, and
    /// the budget the cache was made with ([`PhotographCacheOptions::default`],
    /// whose budget is [`default_budget_bytes`]) bounds the memory (§ "Budget
    /// and eviction" of that spec).
    ///
    /// [`default_budget_bytes`]: sfmtool_core::camera::photograph_cache::default_budget_bytes
    pub(crate) photographs: Arc<PhotographCache>,

    /// The layouts, tiles and levels a panel has asked to have read on the
    /// rayon pool and that are still being read, so each is asked for once,
    /// and the tiles and the level those reads answered. The panels read
    /// through [`display_layout`] with [`display_tiles`] (Image Detail) or
    /// [`display_level`] (the 3D view's camera-view background), or through
    /// [`read_peeked`] (Track View, the Track Table's crops and Annotation
    /// View's endpoint crops), none of which decodes on the GUI thread.
    pub(crate) photograph_requests: PhotographRequests,

    /// Whether the "Load Demo Data" dialog is currently open.
    pub(crate) show_demo_dialog: bool,

    /// Number of points configured in the demo-data dialog (preserved across
    /// opens), held to [`crate::demo_data::POINT_COUNT_RANGE`].
    pub(crate) demo_num_points: u32,

    /// The "Go to Point" dialog: the typed query, its last error, and whether
    /// it is showing. See [`crate::goto_point`].
    pub(crate) goto_point: GotoPointDialog,

    /// *Save Patch...*: the point a menu entry asked to save, and the
    /// directory the last patch file went into. See [`crate::save_patch`].
    pub(crate) save_patch: crate::save_patch::SavePatchState,

    /// The prompt that stands between an unsaved edit and losing it, and what
    /// is waiting on it. See [`crate::close_prompt`].
    pub(crate) close_prompt: crate::close_prompt::ClosePrompt,

    /// The dialog `Bundle Adjust...` opens, and the one decision it takes. See
    /// [`crate::bundle_adjust_prompt`].
    pub(crate) bundle_adjust_prompt: crate::bundle_adjust_prompt::BundleAdjustPrompt,
    /// The dialog that `Refine All Normals ▸ With Settings...` and Track View's
    /// `Normal With Settings...` open; see [`crate::normal_settings_prompt`].
    pub(crate) normal_settings_prompt: crate::normal_settings_prompt::NormalSettingsPrompt,
    /// The settings dialogs of the ops [`AppState::start_op`] runs; see
    /// [`crate::op_settings_prompt`].
    pub(crate) op_settings_prompts: crate::op_settings_prompt::OpSettingsPrompts,

    /// The dialog `Scale to Median Measurement...` opens, and the unit it
    /// asks for. See [`crate::measurement_scale_prompt`].
    pub(crate) measurement_scale_prompt: crate::measurement_scale_prompt::MeasurementScalePrompt,

    /// The dialog `Add Images...` opens: the photographs it offers, which are
    /// checked, and the camera of each. See [`crate::add_images`].
    pub(crate) add_images_prompt: crate::add_images::AddImagesPrompt,

    /// The camera model proposal open on one camera, or `None`. Viewer state,
    /// like the Move Camera lock's pending pose: nothing of it is in a version
    /// until it is applied. See [`crate::camera_model_proposal`].
    pub(crate) camera_model_proposal: Option<crate::camera_model_proposal::CameraModelProposal>,

    /// A node an implicit ending of a camera model proposal pushed a version
    /// on, on the GUI thread, from a call that has no panels in reach (opening
    /// a proposal on another node, a close over the wire). The frame's
    /// `tend_camera_model_proposal` hands it back so the panels drop what they
    /// cached about the node.
    pub(crate) camera_model_switched: Option<ReconId>,

    /// The Image Detail field mode a camera model proposal's opening replaced
    /// with [`FieldMode::ChangeToProposed`], put back when no proposal is open
    /// ([`AppState::sync_proposal_field`]); `None` while no proposal has
    /// replaced it.
    pub(crate) field_before_proposal: Option<FieldMode>,

    /// The workspace path `Save As Minimal...` asks about once its file dialog
    /// has named a file. See [`crate::save_minimal_prompt`].
    pub(crate) save_minimal_prompt: crate::save_minimal_prompt::SaveMinimalPrompt,

    /// The live MCP endpoint, or `None` when the viewer was started without
    /// `--mcp`. See [`crate::mcp`].
    #[cfg(feature = "mcp")]
    pub(crate) mcp: Option<McpStatus>,

    /// The window as it was last observed, or `None` before there is a window
    /// to observe.
    ///
    /// A snapshot rather than a live handle, so that reading the window is a
    /// plain field access from a method that has no `winit::Window` in reach —
    /// Panels ▸ Save Layout…, and the MCP `apply` seam, which is handed
    /// `(&mut AppState, &mut Viewer3D)` — and so the same reads work headlessly
    /// in a test. The frame refreshes it at the top of *every* frame
    /// ([`AppState::observe_window`]), and applying a window layout refreshes
    /// it again after the change, so nothing here can be a frame behind what
    /// was just asked for. See [`crate::window`].
    pub(crate) window: Option<crate::window::WindowInfo>,

    /// The rectangle the window had when it was last observed as `normal`.
    ///
    /// Remembered rather than read, because `winit` reports only the window's
    /// *current* rectangle: once it is maximized, the rectangle it will restore
    /// to is unreadable, and that is the one a saved layout needs. See
    /// `specs/gui/panel-layout.md` § "The window layout file".
    pub(crate) window_normal_rect: Option<crate::window::NormalRect>,

    /// Which panels are docked where.
    ///
    /// State rather than a field of `App`, so that a layout operation is an
    /// `AppState` method with the Action Log in reach — and so the MCP `apply`
    /// seam, which is handed `(&mut AppState, &mut Viewer3D)` and no `App`,
    /// can drive the layout headlessly. `DockState<Tab>` is plain data, with no
    /// GPU or window behind it. See [`crate::layout`].
    pub(crate) dock: DockState<Tab>,

    /// Which panels' tabs have yet to be scrolled into view in their bars.
    pub(crate) tab_bars: crate::dock::TabBars,

    /// The slow queue: the whole-reconstruction edits, and the runs that build
    /// index files first, one at a time.
    ///
    /// A field of the state rather than of `App`, so that the busy check is
    /// where every method that would need it already is: an edit, a cursor
    /// move, a save and a close all ask [`AppState::busy_refusal`] first. See
    /// [`crate::background`].
    pub(crate) slow_queue: crate::background::QueueState,

    /// The fast queue: opening files, the bench steps and the quiet
    /// tasks, one at a time, beside whatever the slow queue runs.
    pub(crate) fast_queue: crate::background::QueueState,

    /// What became of the tasks that finished most recently, oldest first, at
    /// most [`crate::background::FINISHED_KEPT`] of them.
    ///
    /// Kept after the task itself is gone because the answer to "is it done,
    /// and what did it say" outlives the operation: a tool call that was handed
    /// a handle comes back for it by id ([`AppState::task`]). A ring rather than
    /// one slot, because two queues finish independently and a fast task could
    /// otherwise push a slow task's record out before its reader polls. The
    /// Action Log holds the rest.
    pub(crate) finished_tasks: std::collections::VecDeque<crate::background::FinishedTask>,

    /// The task whose phases the Background Tasks panel shows, when a person
    /// has clicked one's name; `None` until then. See
    /// [`crate::background::panel::chosen_task`] for what it falls back to.
    pub(crate) background_phases_of: Option<u64>,

    /// The same "what is running" the two queues answer, in a form a thread
    /// that is not this one can read.
    ///
    /// The MCP server composes its own timeout message, on its own thread, at
    /// the moment the GUI thread has failed to answer, so the one fact that
    /// message needs is the one fact it cannot ask [`AppState`] for. Written
    /// where a queue's running task is set or taken and nowhere else, so the
    /// two cannot disagree. See [`crate::background::Busy`].
    pub(crate) busy_notice: crate::background::BusyNotice,

    /// The id the next background operation takes.
    ///
    /// Monotonic and never reused, so a handle names *which* operation rather
    /// than merely that one was running: a poll arriving after the operation
    /// has finished and been replaced can still tell the two apart.
    pub(crate) next_operation_id: u64,

    /// The id the next quiet task takes ([`AppState::start_quiet_task`]).
    ///
    /// A count of its own rather than [`Self::next_operation_id`], because a
    /// quiet task is never reported on the wire: sharing the count would leave
    /// gaps in the ids an agent is handed, each naming a task no tool knows.
    pub(crate) next_quiet_id: u64,

    /// How a worker tells the event loop there is something to look at.
    ///
    /// A closure rather than the `winit` proxy itself, for the reason
    /// `crate::mcp`'s wake is one: the state, and everything reachable from
    /// it, then depends on no windowing type and a headless test can watch the
    /// wakes by installing its own. `None` where there is no event loop, which
    /// is every test.
    pub(crate) wake: Option<std::sync::Arc<dyn Fn() + Send + Sync>>,

    /// The live evaluation of the tracks on every node's bench: the one
    /// queued as a quiet task in the fast queue, and the inputs each track was
    /// last evaluated for. See [`crate::bench::live`].
    pub(crate) bench_evaluations: crate::bench::live::Evaluations,
    /// The camera model proposal's job, queued as a quiet task in the fast
    /// queue, if one is. What it found is kept on the proposal. See
    /// [`crate::camera_model_proposal::job`].
    pub(crate) proposal_jobs: crate::camera_model_proposal::job::ProposalJobs,

    /// Which observations of the focused bench track are selected: Track
    /// View's highlighted rows, which *Split off N rows* reads and the 3D
    /// viewer's bench figure draws larger when there is exactly one.
    ///
    /// Part of the bench, but not of a version: selecting pushes none and an
    /// undo does not restore it. Undo, redo and a jump clear it instead, as
    /// does a change of focused item. See [`crate::bench::BenchRows`].
    pub(crate) bench_rows: Option<crate::bench::BenchRows>,

    /// The selected vertex of the focused edge item, when one is: drawn larger
    /// in Image Detail and marked on its row in Annotation View, and the one
    /// Image Detail's *Surface on left* and *Surface on right* set. Read
    /// through [`AppState::selected_edge_vertex`], which checks it against the
    /// item, and set through [`AppState::click_item_vertex`].
    ///
    /// Part of no version. It names the same vertex across the item's steps,
    /// an undo or a redo and the delete of an image, and is cleared by a
    /// change of focused item and when the image selection moves to another
    /// image. See [`crate::bench::annotation::SelectedVertex`].
    pub(crate) selected_vertex: Option<crate::bench::annotation::SelectedVertex>,

    /// What Track View or Annotation View shows while its *Edit* box is
    /// ticked: at most one item, on one node's bench, for the whole viewer.
    ///
    /// Beside the selection rather than in a version: focusing and unfocusing
    /// push none, and an undo does not restore it. Changed only through
    /// [`AppState::set_focused_item`], so the selected observations go with
    /// it. See [`crate::bench::FocusedItem`].
    ///
    /// While an item is focused, the selected node is its node and the
    /// selected point is its origin followed to the cursor, or no point: the
    /// selection setters unfocus the item when a selection would break that
    /// ([`AppState::select_point`], [`AppState::select_recon`],
    /// [`AppState::select_image`], [`AppState::select_camera`]), and focusing
    /// selects the item's node and origin.
    pub(crate) focused_item: Option<crate::bench::FocusedItem>,

    /// Every item focused this session, most recently focused first, each
    /// once, of every kind: what ticking Track View's *Edit* box with no point
    /// selected focuses the first track from
    /// ([`AppState::most_recent_item_of`]), and ticking Annotation View's with
    /// no measurement or annotation selected the first item of either of those
    /// kinds ([`AppState::most_recent_measurement_or_annotation_item`]).
    ///
    /// Session state, not part of any version. An entry is moved to the front
    /// whenever its item is focused, and dropped when its node is closed. It
    /// is not dropped when the item leaves the bench, since an undo can put
    /// the item back; a reader skips an entry whose item is not on its
    /// node's bench at the cursor.
    pub(crate) recent_items: Vec<crate::bench::FocusedItem>,

    /// The steps Track View's Surface Tiling Mode runs after a move of the
    /// patch by a handle of the 3D viewer or Image Detail, while they are
    /// under way: Fit, Masked Plane Normal, Fit, Find matches by geometry,
    /// Masked Plane Normal, Fit and Commit, each started once the one before
    /// it has finished; or, after a duplicate in the mode, the drop of the
    /// copy's `out` observations, waiting for its evaluation to settle.
    /// `None` when no such sequence is running.
    ///
    /// Session state, not part of any version: each step it starts pushes its
    /// own. See [`crate::bench::surface_tiling`].
    pub(crate) surface_tiling: Option<crate::bench::surface_tiling::TilingSequence>,

    /// The per-cell state the last *Masked Plane Normal* of each bench track
    /// left, for the next one of that track to start from. Session state, not
    /// part of any version. See
    /// [`crate::bench::masked_plane_states::MaskedPlaneStates`].
    pub(crate) masked_plane_states: crate::bench::masked_plane_states::MaskedPlaneStates,

    /// The viewed tracks: the selected point read as an editable track off
    /// every bench, for the last few points Track View showed, and which of
    /// them is current. Session state, not part of any version. See
    /// [`crate::bench::viewed`].
    pub(crate) viewed_tracks: crate::bench::viewed::ViewedTracks,

    /// The track table cache: at most one track table per node, for the
    /// version at its cursor, which `find_points` and the Track Table panel
    /// read, and *Find points* and the panel's table job fill. Session state,
    /// not part of any version. See [`crate::track_table`].
    pub(crate) track_tables: crate::track_table::TrackTableCache,
    /// The colour residuals last computed for each node, with the version
    /// they are of, which the Colour Model panel and `get_colour_residuals`
    /// read and *Compute colour residuals* fills. Session state, never part of
    /// a version: a close drops the node's. See [`crate::colour_residuals`].
    pub(crate) colour_residuals: crate::colour_residuals::ColourResidualCache,

    /// The Track Table panel's table job: the node the panel asked for this
    /// frame and the job queued for it, if any. See
    /// [`crate::track_table_panel::job`].
    pub(crate) track_table_jobs: crate::track_table_panel::job::TrackTableJobs,

    /// *Build mipmaps*, the quiet task that makes the mipmaps of the
    /// photographs the panels queue in [`Self::photograph_requests`]: the run
    /// queued last, if any. See [`build_mipmaps`].
    pub(crate) build_mipmaps: build_mipmaps::BuildMipmaps,

    /// The display thumbnail rows being filled in on the rayon pool for the
    /// photographs *Build mipmaps* has answered, and the rows landed. See
    /// [`thumbnail_fills`].
    pub(crate) thumbnail_fills: thumbnail_fills::ThumbnailFills,

    /// The Track Table panel's reference picks: the references picked for
    /// visible points that store none, for the version at their node's
    /// cursor, and the quiet task picking them. Session state, not part of
    /// any version. See [`crate::track_table_panel::picks`].
    pub(crate) reference_picks: crate::track_table_panel::picks::ReferencePicks,

    /// What the Track Table's *Filter the 3D view* box asks of the 3D view,
    /// or `None` while the box is clear or the panel is closed. Written by
    /// the panel each frame, read by the frame's mask upload and the
    /// viewport's stats line. See [`crate::filter_3d`].
    pub(crate) filter_3d: Option<crate::filter_3d::Filter3d>,

    /// The Track Table panel's query where `get_track_table_query` reads it
    /// and `set_track_table_query` leaves a new one for the panel to take.
    /// Panel state, not part of any version and not saved. See
    /// [`crate::track_table_panel::PublishedQuery`].
    pub(crate) track_table_query: crate::track_table_panel::PublishedQuery,

    /// The bars Track View's threshold boxes hold while it shows the viewed
    /// track. They judge the readings drawn and change no verdict; a put of
    /// the viewed point carries them onto the new track when they differ from
    /// the defaults ([`AppState::put_point_on_bench`]). Session state, starting
    /// at the bench's default bars, and set only through
    /// [`AppState::set_viewed_thresholds`].
    pub(crate) viewed_thresholds: sfmtool_core::bench::Thresholds,

    /// The temporary workspaces the demo loads wrote, each with its lock
    /// file held. See [`crate::demo_data`].
    ///
    /// The last field, so it drops after the scene: its `Drop` deletes the
    /// workspaces, which the nodes read from.
    pub(crate) demo_workspaces: crate::demo_data::DemoWorkspaces,
}

/// What the viewer says about a live MCP endpoint.
///
/// A window that something else can drive should never look like one that
/// nothing can, so this is announced in two places at once: a window-title
/// suffix ([`AppState::window_title`]) and a header line on the Scene panel.
/// It lives on `AppState` rather than beside the server so both of those can
/// read it without knowing the transport exists.
#[cfg(feature = "mcp")]
pub(crate) struct McpStatus {
    /// The port actually bound, which is not necessarily the one asked for:
    /// `--mcp 0` takes an ephemeral one.
    pub(crate) port: u16,
    /// How many tool calls have been applied. Shown live, so a human can see
    /// the agent working.
    pub(crate) requests: u64,
}

#[cfg(feature = "mcp")]
impl McpStatus {
    pub(crate) fn new(port: u16) -> Self {
        Self { port, requests: 0 }
    }

    /// The URL a human pastes into a client config.
    pub(crate) fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}/mcp", self.port)
    }
}

/// Cached SIFT positions and affine shapes for one image (no descriptors).
pub(crate) struct CachedSiftFeatures {
    /// Feature positions (x, y) in image pixel coordinates. Length = read_count.
    pub(crate) positions_xy: Vec<[f32; 2]>,
    /// Affine shape matrices [[a11, a12], [a21, a22]]. Length = read_count.
    pub(crate) affine_shapes: Vec<[[f32; 2]; 2]>,
    /// How many features a request may ask for and still be answered from
    /// here.
    ///
    /// **Not** how many are in the vectors, which is their length: a read that
    /// asked for more than the file holds got the whole file, and every later
    /// request up to that number is satisfiable without opening it again. A
    /// caller that wants every keypoint asks for `usize::MAX` and is answered
    /// from the cache on its second call.
    pub(crate) read_count: usize,
    /// The stamp of a `.sift` file that is not the one the reconstruction was
    /// built from, or `None` for an entry that holds features. Such an entry
    /// holds none and answers no request; while the file keeps this stamp, it is
    /// neither opened nor warned of again.
    pub(crate) other_extraction: photograph_requests::FileStamp,
}

impl AppState {
    pub(crate) fn new() -> Self {
        Self {
            scene: Vec::new(),
            selected_recon: None,
            last_selected_node: None,
            solo: None,
            selected_image: None,
            selected_camera: None,
            selected_point: None,
            selected_measurement_or_annotation: None,
            selected_endpoint: None,
            look: None,
            image_detail_view: None,
            image_detail_tiles: None,
            image_detail_view_layout: None,
            image_detail_view_serial: 0,
            hovered_image: None,
            hovered_point: None,
            hover_owned: false,
            feature_display: FeatureDisplaySettings::default(),
            intrinsics_display: IntrinsicsDisplaySettings::default(),
            show_points: true,
            show_camera_images: true,
            show_grid: true,
            patch_opacity: 1.0,
            patch_size_log2: 0.0,
            patch_alpha_cutoff: 0.0,
            patch_colour_correction: false,
            patch_view_direction: false,
            action_log: ActionLog::new(),
            point_size_log2: 0.0,
            show_points_at_infinity: true,
            show_target_indicator: false,
            show_all_measurements: false,
            measurement_auto_commit: true,
            infinity_point_px: 3.0,
            show_controls_help: true,
            show_fps: true,
            show_mcp_status_line: true,
            edl_line_thickness: 2.4,
            target_size_multiplier: DEFAULT_TARGET_SIZE_MULTIPLIER,
            target_fog_multiplier: DEFAULT_TARGET_FOG_MULTIPLIER,
            // The fallback until points are loaded, held to the slider like the
            // value measured from them: the product in `f32` is 0.29999998,
            // which the slider shows and holds as 0.3.
            length_scale: crate::viewer_3d::display::Field::LengthScale
                .range()
                .clamp_round(f64::from(DEFAULT_LENGTH_SCALE_MULTIPLIER * 0.03)),
            frustum_size_multiplier: DEFAULT_FRUSTUM_SIZE_MULTIPLIER,
            sift_cache: HashMap::new(),
            sift_indexes: HashMap::new(),
            workspace_caches: Default::default(),
            cluster_patches: HashMap::new(),
            photographs: Arc::new(PhotographCache::new(PhotographCacheOptions::default())),
            photograph_requests: PhotographRequests::default(),
            show_demo_dialog: false,
            demo_num_points: crate::demo_data::DEFAULT_POINT_COUNT,
            goto_point: GotoPointDialog::default(),
            save_patch: crate::save_patch::SavePatchState::default(),
            close_prompt: crate::close_prompt::ClosePrompt::default(),
            bundle_adjust_prompt: crate::bundle_adjust_prompt::BundleAdjustPrompt::default(),
            normal_settings_prompt: Default::default(),
            op_settings_prompts: Default::default(),
            measurement_scale_prompt:
                crate::measurement_scale_prompt::MeasurementScalePrompt::default(),
            add_images_prompt: crate::add_images::AddImagesPrompt::default(),
            camera_model_proposal: None,
            camera_model_switched: None,
            field_before_proposal: None,
            save_minimal_prompt: crate::save_minimal_prompt::SaveMinimalPrompt::default(),
            #[cfg(feature = "mcp")]
            mcp: None,
            window: None,
            window_normal_rect: None,
            dock: Layout::default().to_dock(),
            tab_bars: Default::default(),
            slow_queue: Default::default(),
            fast_queue: Default::default(),
            finished_tasks: Default::default(),
            background_phases_of: None,
            busy_notice: Default::default(),
            next_operation_id: 1,
            next_quiet_id: 1,
            wake: None,
            bench_evaluations: Default::default(),
            proposal_jobs: Default::default(),
            bench_rows: None,
            selected_vertex: None,
            focused_item: None,
            recent_items: Vec::new(),
            surface_tiling: None,
            masked_plane_states: Default::default(),
            viewed_tracks: Default::default(),
            track_tables: Default::default(),
            colour_residuals: Default::default(),
            track_table_jobs: Default::default(),
            build_mipmaps: Default::default(),
            thumbnail_fills: Default::default(),
            reference_picks: Default::default(),
            filter_3d: None,
            track_table_query: Default::default(),
            viewed_thresholds: Default::default(),
            demo_workspaces: Default::default(),
        }
    }

    /// Append `node` to the scene and select it.
    ///
    /// The single node-arrival path: file loads, the CLI and demo
    /// data all come through here, so none of them can forget that arriving is also
    /// a selection change. Selecting the new node clears the image and point
    /// selection per the finer-selection invariant — you opened this file to
    /// look at it, and no panel should be left showing another file's row.
    pub(crate) fn append_node(&mut self, mut node: SceneNode) -> ReconId {
        node.label = unique_label(&self.scene, &node.label);
        let id = node.id;
        self.scene.push(node);
        // Selecting the new node unfocuses an item on another, and that row is
        // written: leaving an item is not implied by the file's arrival.
        self.unfocus_off_node(id);
        // Muted: arriving *is* a selection change, but the caller's own entry
        // ("Opened x from …", "Loaded demo data") is the action,
        // and a `Selected reconstruction x` beneath it would say nothing more.
        self.action_log.mute();
        self.select_recon(id);
        self.action_log.unmute();
        self.hovered_image = None;
        self.hovered_point = None;
        // Arriving also ends any solo: you opened this file to look at it, and
        // a solo left over from before would hide it the moment it loaded.
        self.solo = None;
        id
    }

    /// A node's label, or a placeholder if it has already left the scene.
    fn label_of(&self, id: ReconId) -> String {
        self.node(id)
            .map(|node| node.label.clone())
            .unwrap_or_default()
    }

    /// Remove a node from the scene and unwind everything that pointed into it.
    ///
    /// The renderer releases its bundle separately, from `retain_nodes` on the
    /// next frame; the camera view is dropped by the same frame's check in
    /// `app.rs`, which covers *every* way a node can leave the scene.
    ///
    /// Refused while a background operation is running on the node: its answer
    /// would have nowhere to land, and the refusal says so rather than leaving
    /// a worker computing a version for a node that is gone.
    pub(crate) fn close_node(&mut self, id: ReconId) -> Result<(), String> {
        if let Some(why) = self.busy_refusal(id) {
            return Err(why);
        }
        let Some(label) = self.node(id).map(|node| node.label.clone()) else {
            return Ok(());
        };
        self.scene.retain(|n| n.id != id);
        self.forget_recon(id);
        self.forget_closed_mipmaps();
        if self.selected_recon == Some(id) {
            // Fall back to the first remaining node; an empty scene means no
            // selection, and panels show their empty-state text.
            self.selected_recon = self.scene.first().map(|n| n.id);
        }
        if self.solo == Some(id) {
            // Closing the soloed node ends the solo rather than promoting the
            // next one: a solo naming a node that is gone would hide the whole
            // scene, with nothing left on screen to explain why.
            self.solo = None;
        }
        self.action_log
            .record(Kind::File, format!("Closed {label}"));
        Ok(())
    }

    /// Clear the whole scene.
    ///
    /// One entry, not one per node: `Close All` is a single action, and a
    /// twelve-node scene should not push twelve lines through the log for it.
    ///
    /// Refused as a whole while a background operation locks a node, since
    /// that node is one of the ones this would close. An open locks no node,
    /// and the files it lands are appended to the empty scene.
    pub(crate) fn close_all(&mut self) -> Result<(), String> {
        if let Some((_, why)) = self.locked_nodes().into_iter().next() {
            return Err(why);
        }
        let closed = self.scene.len();
        self.scene.clear();
        self.selected_recon = None;
        self.solo = None;
        self.selected_image = None;
        self.selected_camera = None;
        self.selected_point = None;
        self.selected_measurement_or_annotation = None;
        self.selected_endpoint = None;
        self.look = None;
        self.image_detail_view = None;
        self.image_detail_view_layout = None;
        self.hovered_image = None;
        self.hovered_point = None;
        self.bench_rows = None;
        self.selected_vertex = None;
        self.focused_item = None;
        self.recent_items.clear();
        self.viewed_tracks.clear();
        self.track_tables.clear();
        self.colour_residuals.clear();
        self.masked_plane_states.clear();
        self.sift_cache.clear();
        self.sift_indexes.clear();
        self.workspace_caches.get_mut().clear();
        self.cluster_patches.clear();
        self.forget_closed_mipmaps();
        if closed > 0 {
            self.action_log
                .record(Kind::File, format!("Closed all ({closed})"));
        }
        Ok(())
    }

    /// Drop every cache entry and every selection/hover ref belonging to `id`.
    ///
    /// Does *not* touch `scene` or `selected_recon` — the callers differ on
    /// what should happen to those (a close falls back, an edit that renumbers
    /// leaves them where they are).
    fn forget_recon(&mut self, id: ReconId) {
        self.sift_cache.retain(|image, _| image.recon != id);
        self.forget_index_files(id);
        self.selected_image = self.selected_image.filter(|i| i.recon != id);
        self.selected_camera = self.selected_camera.filter(|c| c.recon != id);
        self.selected_point = self.selected_point.filter(|p| p.recon != id);
        self.keep_measurement_or_annotation_in(|recon| recon != id);
        self.look = self.look.filter(|(image, _)| image.recon != id);
        self.image_detail_view = self.image_detail_view.filter(|view| view.image.recon != id);
        if self.image_detail_view.is_none() {
            self.image_detail_view_layout = None;
        }
        self.hovered_image = self.hovered_image.filter(|i| i.recon != id);
        self.hovered_point = self.hovered_point.filter(|p| p.recon != id);
        self.bench_rows = self.bench_rows.take().filter(|rows| rows.recon != id);
        self.selected_vertex = self.selected_vertex.filter(|v| v.item.node != id);
        self.focused_item = self.focused_item.filter(|focused| focused.node != id);
        self.recent_items.retain(|recent| recent.node != id);
        self.viewed_tracks.forget_node(id);
        self.track_tables.forget_node(id);
        self.colour_residuals.forget_node(id);
        self.masked_plane_states.forget_node(id);
    }

    /// Take the panel's own reading of the view it drew and of the tiles it drew
    /// it with, with the dock rectangle it was laid out in and a serial for the
    /// frame that published it.
    ///
    /// The one door for [`Self::image_detail_view`], so the three things a view
    /// tool has to know about a reading -- what it says, which layout it says it
    /// of, and how recent it is -- cannot come apart.
    pub(crate) fn publish_image_detail_view(
        &mut self,
        view: ViewGeometry,
        tiles: Option<crate::image_detail::DrawnTiles>,
    ) {
        self.image_detail_view_layout =
            crate::dock::panel_body_points(&self.dock, crate::dock::Tab::ImageDetail);
        self.image_detail_view = Some(view);
        self.image_detail_tiles = tiles;
        self.image_detail_view_serial = self.image_detail_view_serial.wrapping_add(1);
    }

    /// Whether [`Self::image_detail_view`] still describes the panel as the dock
    /// now has it.
    ///
    /// The condition for answering a view request from the standing reading
    /// rather than from the frame that draws next. The dock's leaf rectangle is
    /// the comparison rather than the panel's own body size, because the two are
    /// different quantities -- egui's margins come off the leaf before the panel
    /// measures what is left -- and only the leaf is readable without drawing.
    /// Equal rectangles mean the panel is laid out where it was when it last
    /// published; anything else, a re-split, a resize, a panel not docked at all,
    /// means the reading is about a panel that is gone.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn image_detail_view_is_current(&self) -> bool {
        self.image_detail_view.is_some()
            && self.image_detail_view_layout
                == crate::dock::panel_body_points(&self.dock, crate::dock::Tab::ImageDetail)
    }

    /// Select a reconstruction directly.
    ///
    /// Image and point selections belonging to *other* nodes are cleared: the
    /// invariant is that all finer selection state lives inside the selected
    /// reconstruction, so no two panels ever show different files' selections.
    /// Hover is exempt — it is transient and may touch any visible node.
    ///
    /// A focused item on another node is unfocused, since the selected node
    /// is the focused item's while one is focused.
    pub(crate) fn select_recon(&mut self, id: ReconId) {
        self.unfocus_off_node(id);
        let moved = self.selected_recon != Some(id);
        self.selected_recon = Some(id);
        self.last_selected_node = Some(id);
        self.selected_image = self.selected_image.filter(|i| i.recon == id);
        self.selected_camera = self.selected_camera.filter(|c| c.recon == id);
        self.selected_point = self.selected_point.filter(|p| p.recon == id);
        self.keep_measurement_or_annotation_in(|recon| recon == id);
        if moved {
            let label = self.label_of(id);
            self.action_log.record_run(
                Kind::Selection,
                "reconstruction",
                format!("Selected reconstruction {label}"),
            );
        }
    }

    /// Solo `id`, or end the solo if it is already the soloed node.
    ///
    /// Solo is not selection: it changes what is *drawn* and nothing else, so
    /// this leaves `selected_recon` and every finer selection exactly as they
    /// were. Soloing a second node moves the solo rather than adding to it —
    /// "show only this one" has one answer.
    pub(crate) fn toggle_solo(&mut self, id: ReconId) {
        self.set_solo((self.solo != Some(id)).then_some(id));
    }

    /// Solo one node, or end the solo — the *set* form, which the MCP
    /// `solo_reconstruction` tool needs because an agent issuing a toggle cannot
    /// know the outcome without reading the scene first, and a retried call
    /// would undo itself.
    ///
    /// [`AppState::toggle_solo`] resolves the click into a request and comes
    /// through here, so the two cannot disagree about what soloing does or
    /// about what the log says it did.
    pub(crate) fn set_solo(&mut self, solo: Option<ReconId>) {
        if self.solo == solo {
            return;
        }
        self.solo = solo;
        let text = match solo {
            Some(id) => format!("Soloed {}", self.label_of(id)),
            None => "Ended the solo".to_string(),
        };
        self.action_log.record(Kind::Scene, text);
    }

    /// The camera an image uses, when the image ref still resolves: which
    /// shared camera it belongs to, not the intrinsics it was taken with.
    pub(crate) fn camera_of(&self, image: ImageRef) -> Option<CameraRef> {
        let node = self.node(image.recon)?;
        let camera = node
            .recon()
            .image_set
            .images
            .get(image.index())?
            .camera_index as usize;
        Some(CameraRef::new(image.recon, camera))
    }

    /// Select an image — and with it the reconstruction that owns it and the
    /// camera it was taken through.
    ///
    /// The one place an image selection is *set* — the recon-scoped paths
    /// (`select_recon`, `forget_recon`, `close_all`) only ever clear it — so
    /// no caller can leave `selected_camera` naming another image's lens.
    /// Passing `None`
    /// deselects the image and **keeps** the camera: dismissing a photograph
    /// says nothing about the lens, and collapsing the intrinsics with it
    /// would be a surprise. A second `Esc`, finding no image, clears the
    /// camera through [`AppState::select_camera`].
    ///
    /// An image of another node than the focused item's unfocuses the item;
    /// an image of its own node keeps it focused, which is how a person moves
    /// between the photographs an item is being worked on in.
    pub(crate) fn select_image(&mut self, image: Option<ImageRef>) {
        if let Some(image) = image {
            self.unfocus_off_node(image.recon);
        }
        let moved = self.selected_image != image;
        let had_one = self.selected_image.is_some();
        self.selected_image = image;
        // A look belongs to the gesture that asked for it, and this is every
        // other gesture: clearing here is what makes "selecting an image any
        // other way moves nothing in the detail panel" a property of the
        // single door rather than of each caller.
        // [`AppState::look_at_in_image`] sets it again after calling through.
        self.look = None;
        let Some(image) = image else {
            if moved && had_one {
                self.action_log.record(Kind::Selection, "Deselected image");
            }
            return;
        };
        self.selected_recon = Some(image.recon);
        self.last_selected_node = Some(image.recon);
        self.selected_camera = self.camera_of(image);
        self.selected_point = self.selected_point.filter(|p| p.recon == image.recon);
        self.keep_measurement_or_annotation_in(|recon| recon == image.recon);
        if moved {
            // The endpoint is a pixel of the image it was selected with, so
            // another image leaves it; `select_endpoint` sets it after this.
            // So is an edge item's vertex, which `select_item_vertex` sets.
            self.selected_endpoint = None;
            self.selected_vertex = None;
            let text = format!(
                "Selected image {} in {}",
                self.image_name(image),
                self.label_of(image.recon)
            );
            self.action_log.record_run(Kind::Selection, "image", text);
        }
    }

    /// Select `image` and ask the Image Detail panel to bring `pixel`, a
    /// place in that image's own source pixels, into view with it.
    ///
    /// What a row click in either mode of Track View calls: the row is
    /// an *observation*, so the image is only half of what it names, and at a
    /// zoomed-in view the other half can sit off-screen. The selection itself
    /// is [`AppState::select_image`]'s, so the coupling rules and the Action
    /// Log row are the ones every other selection gets; what is added is the
    /// pixel, which the dock hands the panel on the frame it shows that image.
    pub(crate) fn reveal_in_image(&mut self, image: ImageRef, pixel: [f32; 2]) {
        self.look_at_in_image(image, Look::Reveal { pixel });
    }

    /// Select `image` and ask the Image Detail panel to look at what `look`
    /// names when it next shows it.
    ///
    /// The general form [`AppState::reveal_in_image`] is the row click's case
    /// of, and what the wire's `set_image_detail_view` calls. The selection is
    /// [`AppState::select_image`]'s either way, so the coupling rules and the
    /// Action Log row are the ones every other selection gets -- and a call
    /// naming the image already selected moves nothing and records nothing,
    /// which is what makes "look at this pixel of the photograph I am already
    /// on" one event rather than two.
    pub(crate) fn look_at_in_image(&mut self, image: ImageRef, look: Look) {
        self.select_image(Some(image));
        self.look = Some((image, look));
    }

    /// Take the pending look when it names `image`, leaving `None` behind.
    ///
    /// Taken rather than read: the view it asks for is a one-off, and a request
    /// left standing would re-frame the panel on every later frame, undoing
    /// whatever the user panned to next.
    pub(crate) fn take_look(&mut self, image: ImageRef) -> Option<Look> {
        match self.look {
            Some((of, look)) if of == image => {
                self.look = None;
                Some(look)
            }
            _ => None,
        }
    }

    /// An image's `.sfmr` name, or a placeholder when the ref no longer
    /// resolves. Only ever used to build a log entry.
    pub(crate) fn image_name(&self, image: ImageRef) -> String {
        self.node(image.recon)
            .and_then(|node| node.recon().image_set.images.get(image.index()))
            .map(|i| i.name.clone())
            .unwrap_or_else(|| format!("#{}", image.index()))
    }

    /// Select a camera, and with it the reconstruction that owns it.
    ///
    /// Clears `selected_image` unless the selected image already uses this
    /// camera — asking for a *different* lens is a statement that the image on
    /// screen is no longer what is being looked at, while asking for the one
    /// it already uses is not, and clearing there would throw an image away
    /// for clicking the row that is already highlighted for it.
    ///
    /// Written from the Scene panel's Camera Intrinsics rows, and the only
    /// place `selected_camera` is set to a camera: everything else — the
    /// recon-scoped filters, [`AppState::select_image`] — either clears it or
    /// derives it from an image, so the invariant has one door.
    ///
    /// A camera of another node than the focused item's unfocuses the item,
    /// as [`AppState::select_image`] does.
    pub(crate) fn select_camera(&mut self, camera: Option<CameraRef>) {
        if let Some(camera) = camera {
            self.unfocus_off_node(camera.recon);
        }
        let moved = self.selected_camera != camera;
        let had_one = self.selected_camera.is_some() || self.selected_image.is_some();
        self.selected_camera = camera;
        let Some(camera) = camera else {
            // Clearing the camera clears the image with it. An image implies
            // its camera, so leaving one selected without the other is exactly
            // the state the invariant forbids — and the guarantee is that no
            // caller *can* reach it, not that no caller currently tries.
            self.selected_image = None;
            if had_one {
                self.action_log
                    .record(Kind::Selection, "Deselected camera intrinsics");
            }
            return;
        };
        self.selected_recon = Some(camera.recon);
        self.last_selected_node = Some(camera.recon);
        let image_uses_it = self
            .selected_image
            .is_some_and(|image| self.camera_of(image) == Some(camera));
        if !image_uses_it {
            self.selected_image = None;
        }
        self.selected_point = self.selected_point.filter(|p| p.recon == camera.recon);
        self.keep_measurement_or_annotation_in(|recon| recon == camera.recon);
        if moved {
            let text = format!(
                "Selected camera intrinsics #{} in {}",
                camera.index(),
                self.label_of(camera.recon)
            );
            self.action_log
                .record_run(Kind::Selection, "camera intrinsics", text);
        }
    }

    /// Drop every selection at once, as one action.
    ///
    /// One entry rather than three: `clear_selection` is a single request, and
    /// the image, the intrinsics and the point going together is what it means
    /// rather than three things that happened to coincide.
    ///
    /// Only `mcp::write` calls this; the UI clears a selection with a click on
    /// empty space or a Ctrl-click on the item selected.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn clear_selection(&mut self) {
        if self.selected_image.is_none()
            && self.selected_camera.is_none()
            && self.selected_point.is_none()
            && self.selected_measurement_or_annotation.is_none()
            && self.selected_vertex.is_none()
        {
            return;
        }
        self.action_log.mute();
        // `select_camera(None)` clears the image with it, so "everything" is
        // that followed by the point and the selected measurement or
        // annotation.
        self.select_camera(None);
        self.selected_point = None;
        self.selected_measurement_or_annotation = None;
        self.selected_endpoint = None;
        self.selected_vertex = None;
        self.action_log.unmute();
        self.action_log.record(Kind::Selection, "Cleared selection");
    }

    /// The selected stored measurement, or `None` where none is selected or
    /// an annotation is.
    pub(crate) fn selected_measurement(&self) -> Option<MeasurementRef> {
        match self.selected_measurement_or_annotation {
            Some(MeasurementOrAnnotationRef::Measurement(measurement)) => Some(measurement),
            Some(MeasurementOrAnnotationRef::Annotation(_)) | None => None,
        }
    }

    /// The selected stored annotation, or `None` where none is selected or a
    /// measurement is.
    pub(crate) fn selected_annotation(&self) -> Option<AnnotationRef> {
        match self.selected_measurement_or_annotation {
            Some(MeasurementOrAnnotationRef::Annotation(annotation)) => Some(annotation),
            Some(MeasurementOrAnnotationRef::Measurement(_)) | None => None,
        }
    }

    /// The focused item's origin followed to the cursor where the item is a
    /// measurement or an annotation, or `None` when no such item is focused,
    /// it has no origin, or its row is gone.
    ///
    /// While a measurement item or an annotation item is focused, the one
    /// selection is this or none.
    pub(crate) fn focused_measurement_or_annotation_origin(
        &self,
    ) -> Option<MeasurementOrAnnotationRef> {
        self.focused_measurement_origin()
            .map(MeasurementOrAnnotationRef::Measurement)
            .or_else(|| {
                self.focused_annotation_origin()
                    .map(MeasurementOrAnnotationRef::Annotation)
            })
    }

    /// Whether the focused item is a measurement or an annotation: the two
    /// kinds of item that keep the one selection on their origin.
    pub(crate) fn focused_measurement_or_annotation_item(&self) -> bool {
        matches!(
            self.focused_item_kind(),
            Some(
                sfmtool_core::bench::ItemKind::Measurement
                    | sfmtool_core::bench::ItemKind::Annotation
            )
        )
    }

    /// Unfocus a focused measurement or annotation item whose origin is not
    /// `selected`, the stored row about to be selected, with its `Stopped
    /// editing` row. A focused track stays.
    fn leave_focused_item_not_from(&mut self, selected: MeasurementOrAnnotationRef) {
        if self.focused_measurement_or_annotation_item()
            && self.focused_measurement_or_annotation_origin() != Some(selected)
        {
            self.leave_focused_item();
        }
    }

    /// Clear the one selection where it is a measurement, and the endpoint
    /// with it. A selected annotation stays.
    fn clear_selected_measurement(&mut self) {
        if self.selected_measurement().is_some() {
            self.selected_measurement_or_annotation = None;
            self.selected_endpoint = None;
        }
    }

    /// Clear the one selection where it is an annotation. A selected
    /// measurement stays.
    fn clear_selected_annotation(&mut self) {
        if self.selected_annotation().is_some() {
            self.selected_measurement_or_annotation = None;
        }
    }

    /// Keep the selected measurement or annotation only where `keep` holds of
    /// its node, and the endpoint only with a selected measurement: the
    /// recon-scoped half of every selection setter.
    fn keep_measurement_or_annotation_in(&mut self, keep: impl Fn(ReconId) -> bool) {
        self.selected_measurement_or_annotation = self
            .selected_measurement_or_annotation
            .filter(|selected| keep(selected.recon()));
        if self.selected_measurement().is_none() {
            self.selected_endpoint = None;
        }
    }

    /// Select a measurement, and with it the reconstruction that holds it.
    ///
    /// **Selecting a measurement selects nothing else**: neither endpoint's
    /// image nor its point, so the 3D view and Image Detail stay where they
    /// are. It clears the selected endpoint, and **replaces a selected
    /// annotation**, since there is one selection for the two, with the one
    /// `Selected …` row and no `Deselected …` row. The other selections are
    /// kept inside the measurement's reconstruction as [`Self::select_recon`]
    /// keeps them. A measurement the version on screen does not hold selects
    /// nothing. Selecting the measurement already selected changes nothing
    /// and writes no row.
    ///
    /// **Selecting any measurement but a focused measurement item's origin
    /// unfocuses the item**, with its `Stopped editing` row before the
    /// selection's own, as selecting a point does for a focused track. A
    /// focused annotation item is unfocused by any measurement, since none is
    /// its origin.
    pub(crate) fn select_measurement(&mut self, measurement: MeasurementRef) {
        if self.distance_row(measurement).is_none() {
            return;
        }
        self.leave_focused_item_not_from(MeasurementOrAnnotationRef::Measurement(measurement));
        self.select_recon(measurement.recon);
        if self.selected_measurement() == Some(measurement) {
            return;
        }
        self.selected_measurement_or_annotation =
            Some(MeasurementOrAnnotationRef::Measurement(measurement));
        self.selected_endpoint = None;
        let text = format!(
            "Selected {} in {}",
            measurement.lower_title(),
            self.label_of(measurement.recon)
        );
        self.action_log
            .record_run(Kind::Selection, "measurement", text);
    }

    /// Select an endpoint of a distance measurement, as a click on its block
    /// in Annotation View does: the measurement, then the endpoint's image,
    /// with the endpoint's pixel for Image Detail to reveal
    /// ([`Self::reveal_in_image`]), then the endpoint. The selected point is
    /// left alone, as a Track View row click leaves the track's point alone.
    ///
    /// A measurement the version on screen does not hold selects nothing.
    pub(crate) fn select_endpoint(&mut self, measurement: MeasurementRef, side: EndpointSide) {
        let Some(row) = self.distance_row(measurement) else {
            return;
        };
        self.select_measurement(measurement);
        // An endpoint not placed is selected with nothing to reveal.
        let placed = row.endpoint(side);
        let in_set = placed.is_some_and(|e| {
            self.node(measurement.recon)
                .is_some_and(|node| (e.image as usize) < node.recon().image_set.images.len())
        });
        if let (true, Some(e)) = (in_set, placed) {
            let image = e.image as usize;
            let [x, y] = e.pixel;
            self.reveal_in_image(
                ImageRef::new(measurement.recon, image),
                [x as f32, y as f32],
            );
        }
        if self.selected_endpoint != Some(side) {
            self.selected_endpoint = Some(side);
            let text = format!(
                "Selected endpoint {} of {} in {}",
                side.letter(),
                measurement.lower_title(),
                self.label_of(measurement.recon)
            );
            self.action_log
                .record_run(Kind::Selection, "measurement endpoint", text);
        }
    }

    /// The stored distance measurement `measurement` names, in the version its
    /// node shows, or `None` where that version has no such row.
    pub(crate) fn distance_row(
        &self,
        measurement: MeasurementRef,
    ) -> Option<crate::measurements::DistanceRow> {
        let node = self.node(measurement.recon)?;
        match measurement.kind {
            crate::measurements::MeasurementKind::Distance => {
                crate::measurements::distance_rows(node.edited().measurements())
                    .into_iter()
                    .nth(measurement.index())
            }
        }
    }

    /// Move the selected distance measurement of node `id` to the row `rows`
    /// puts it at, an edit's map from each old row to its new one, or clear it
    /// where the edit dropped its row.
    pub(crate) fn follow_measurement_rows(&mut self, id: ReconId, rows: &[Option<u32>]) {
        let Some(measurement) = self.selected_measurement().filter(|m| m.recon == id) else {
            return;
        };
        match rows.get(measurement.index()).copied().flatten() {
            Some(index) => {
                self.selected_measurement_or_annotation =
                    Some(MeasurementOrAnnotationRef::Measurement(MeasurementRef {
                        index,
                        ..measurement
                    }));
            }
            None => self.clear_selected_measurement(),
        }
    }

    /// Carry the selected measurement of node `id` across one step of an undo
    /// or a redo: through the measurement map of the step that made version
    /// `step` ([`crate::document::MeasurementMap`]), forward on a redo onto
    /// `step`, and inverted on an undo of `step`. A row the step dropped
    /// clears the selection. A row an appending commit added keeps its index
    /// here, since that commit's map is the identity; the move that walks
    /// these steps then calls [`Self::prune_measurement_selection`], which
    /// clears it where the version landed on holds no such row.
    ///
    /// What keeps an undo of a measurement delete or an image delete on the
    /// measurement that was selected, rather than on whatever row now has its
    /// index.
    pub(crate) fn follow_measurement_step(
        &mut self,
        id: ReconId,
        step: crate::document::VersionSerial,
        undo: bool,
    ) {
        let Some(measurement) = self.selected_measurement().filter(|m| m.recon == id) else {
            return;
        };
        let Some(map) = self
            .node(id)
            .and_then(|node| node.history.measurement_map_of(step))
        else {
            return;
        };
        let moved = if undo {
            map.inverse(measurement.kind, measurement.index)
        } else {
            map.forward(measurement.kind, measurement.index)
        };
        match moved {
            Some(index) => {
                self.selected_measurement_or_annotation =
                    Some(MeasurementOrAnnotationRef::Measurement(MeasurementRef {
                        index,
                        ..measurement
                    }));
            }
            None => self.clear_selected_measurement(),
        }
    }

    /// Clear the measurement selection where the version on screen no longer
    /// holds its row.
    ///
    /// The edits that renumber rows (deleting an image, deleting a
    /// measurement) carry the selection with them
    /// ([`Self::follow_measurement_rows`]), and an undo or a redo across them
    /// carries it back ([`Self::follow_measurement_step`]), so a row that is
    /// still there is the measurement that was selected. This catches what
    /// neither reaches: a version arrived at that holds fewer rows than the
    /// index, such as an undo past a commit that appended the selected row.
    /// The selection is cleared there, and stays cleared when a later step
    /// brings the row back. Called once a frame, before the panels draw.
    pub(crate) fn prune_measurement_selection(&mut self) {
        let Some(measurement) = self.selected_measurement() else {
            return;
        };
        let held = self.node(measurement.recon).is_some_and(|node| {
            measurement.index()
                < crate::measurements::measurement_count(node.edited().measurements())
        });
        if !held {
            self.clear_selected_measurement();
        }
    }

    /// Whether the version node `annotation.recon` shows stores the row
    /// `annotation` names.
    pub(crate) fn holds_annotation(&self, annotation: AnnotationRef) -> bool {
        self.node(annotation.recon).is_some_and(|node| {
            annotation.index() < annotation.kind.count(node.edited().annotations())
        })
    }

    /// Select a stored annotation, and with it the reconstruction that holds
    /// it.
    ///
    /// **Selecting an annotation selects nothing else**: no image of its
    /// vertices and no point, so the 3D view and Image Detail stay where they
    /// are, and a focused track is left as it is. It **replaces a selected
    /// measurement**, and clears the selected endpoint with it, since there
    /// is one selection for the two, with the one `Selected …` row and no
    /// `Deselected …` row. The other selections are kept inside the
    /// annotation's reconstruction as [`Self::select_recon`] keeps them. An
    /// annotation the version on screen does not hold selects nothing.
    /// Selecting the annotation already selected changes nothing and writes
    /// no row.
    ///
    /// **Selecting any annotation but a focused annotation item's origin
    /// unfocuses the item**, with its `Stopped editing` row before the
    /// selection's own, as selecting a measurement does for a focused
    /// measurement item. A focused measurement item is unfocused by any
    /// annotation, since none is its origin.
    pub(crate) fn select_annotation(&mut self, annotation: AnnotationRef) {
        if !self.holds_annotation(annotation) {
            return;
        }
        self.leave_focused_item_not_from(MeasurementOrAnnotationRef::Annotation(annotation));
        self.select_recon(annotation.recon);
        if self.selected_annotation() == Some(annotation) {
            return;
        }
        self.selected_measurement_or_annotation =
            Some(MeasurementOrAnnotationRef::Annotation(annotation));
        self.selected_endpoint = None;
        let text = format!(
            "Selected {} in {}",
            annotation.lower_title(),
            self.label_of(annotation.recon)
        );
        self.action_log
            .record_run(Kind::Selection, "annotation", text);
    }

    /// Drop the annotation selection alone.
    pub(crate) fn deselect_annotation(&mut self) {
        if let Some(annotation) = self.selected_annotation() {
            self.selected_measurement_or_annotation = None;
            self.action_log.record(
                Kind::Selection,
                format!("Deselected {}", annotation.kind.name()),
            );
        }
    }

    /// A click on a stored annotation (G1): a click selects it
    /// ([`Self::select_annotation`]). A Ctrl-click on the annotation already
    /// selected deselects it ([`Self::deselect_annotation`]).
    pub(crate) fn click_annotation(&mut self, annotation: AnnotationRef, click: Click) {
        if click.toggles() && self.selected_annotation() == Some(annotation) {
            self.deselect_annotation();
        } else {
            self.select_annotation(annotation);
        }
    }

    /// Move the selected edge of node `id` to the row `rows` puts it at, an
    /// edit's map from each old row to its new one, or clear it where the
    /// edit dropped its row.
    pub(crate) fn follow_annotation_rows(&mut self, id: ReconId, rows: &[Option<u32>]) {
        let Some(annotation) = self.selected_annotation().filter(|a| a.recon == id) else {
            return;
        };
        self.selected_measurement_or_annotation = rows
            .get(annotation.index())
            .copied()
            .flatten()
            .map(|index| {
                MeasurementOrAnnotationRef::Annotation(AnnotationRef {
                    index,
                    ..annotation
                })
            });
    }

    /// Carry the selected annotation of node `id` across one step of an undo
    /// or a redo: through the annotation map of the step that made version
    /// `step` ([`crate::document::AnnotationMap`]), forward on a redo onto
    /// `step`, and inverted on an undo of `step`, as
    /// [`Self::follow_measurement_step`] carries the selected measurement. A
    /// row the step dropped clears the selection. A row an appending commit
    /// added keeps its index here, since that commit's map is the identity;
    /// the move that walks these steps then calls
    /// [`Self::prune_annotation_selection`], which clears it where the
    /// version landed on holds no such row.
    ///
    /// What keeps an undo of an annotation delete or an image delete on the
    /// annotation that was selected, and not on whatever row now has its
    /// index.
    pub(crate) fn follow_annotation_step(
        &mut self,
        id: ReconId,
        step: crate::document::VersionSerial,
        undo: bool,
    ) {
        let Some(annotation) = self.selected_annotation().filter(|a| a.recon == id) else {
            return;
        };
        let Some(map) = self
            .node(id)
            .and_then(|node| node.history.annotation_map_of(step))
        else {
            return;
        };
        let moved = if undo {
            map.inverse(annotation.kind, annotation.index)
        } else {
            map.forward(annotation.kind, annotation.index)
        };
        self.selected_measurement_or_annotation = moved.map(|index| {
            MeasurementOrAnnotationRef::Annotation(AnnotationRef {
                index,
                ..annotation
            })
        });
    }

    /// Clear the annotation selection where the version on screen no longer
    /// holds its row. Called once a frame, before the panels draw, as
    /// [`Self::prune_measurement_selection`] is.
    pub(crate) fn prune_annotation_selection(&mut self) {
        if self
            .selected_annotation()
            .is_some_and(|annotation| !self.holds_annotation(annotation))
        {
            self.clear_selected_annotation();
        }
    }

    /// Drop the point selection alone.
    pub(crate) fn deselect_point(&mut self) {
        if self.selected_point.take().is_some() {
            self.action_log.record(Kind::Selection, "Deselected point");
        }
    }

    /// Drop the measurement selection, and its endpoint with it.
    ///
    /// A focused measurement item stays focused: while one is, the selected
    /// measurement is its origin or none, and none is what this leaves.
    pub(crate) fn deselect_measurement(&mut self) {
        self.selected_endpoint = None;
        if self.selected_measurement().is_some() {
            self.selected_measurement_or_annotation = None;
            self.action_log
                .record(Kind::Selection, "Deselected measurement");
        }
    }

    /// Drop the endpoint selection alone, keeping its measurement.
    pub(crate) fn deselect_endpoint(&mut self) {
        if self.selected_endpoint.take().is_some() {
            self.action_log
                .record(Kind::Selection, "Deselected endpoint");
        }
    }

    /// A click on a reconstruction's row (G1), either click: select it
    /// ([`Self::select_recon`]). A reconstruction is selected whenever one is
    /// loaded, since it is what the panels show, so a Ctrl-click does not
    /// clear it, and on the selected one keeps every selection inside it.
    pub(crate) fn click_recon(&mut self, id: ReconId, _click: Click) {
        self.select_recon(id);
    }

    /// A click on an image (G1): a click selects it, and where `reveal` names
    /// a pixel of it asks Image Detail to bring that pixel into view
    /// ([`Self::reveal_in_image`]). A Ctrl-click on the image already
    /// selected deselects it and keeps its camera, as `select_image(None)`
    /// does.
    pub(crate) fn click_image(&mut self, image: ImageRef, reveal: Option<[f32; 2]>, click: Click) {
        if click.toggles() && self.selected_image == Some(image) {
            self.select_image(None);
            return;
        }
        match reveal {
            Some(pixel) => self.reveal_in_image(image, pixel),
            None => self.select_image(Some(image)),
        }
    }

    /// A click on a camera (G1): a click selects it ([`Self::select_camera`]).
    /// A Ctrl-click on the camera already selected deselects it, and the image
    /// taken through it with it, as `select_camera(None)` does.
    pub(crate) fn click_camera(&mut self, camera: CameraRef, click: Click) {
        if click.toggles() && self.selected_camera == Some(camera) {
            self.select_camera(None);
        } else {
            self.select_camera(Some(camera));
        }
    }

    /// A click on a point (G1): a click selects it ([`Self::select_point`]). A
    /// Ctrl-click on the point already selected deselects it
    /// ([`Self::deselect_point`]), which keeps a focused item focused.
    pub(crate) fn click_point(&mut self, point: PointRef, click: Click) {
        if click.toggles() && self.selected_point == Some(point) {
            self.deselect_point();
        } else {
            self.select_point(point);
        }
    }

    /// A click on one view of a point, which the point and an image name (G1):
    /// a click selects both. A Ctrl-click on the view already selected
    /// deselects the point ([`Self::deselect_point`]), and the image stays.
    pub(crate) fn click_view(&mut self, point: PointRef, image: ImageRef, click: Click) {
        if click.toggles()
            && self.selected_point == Some(point)
            && self.selected_image == Some(image)
        {
            self.deselect_point();
        } else {
            self.select_image(Some(image));
            self.select_point(point);
        }
    }

    /// A click on a stored measurement (G1): a click selects it
    /// ([`Self::select_measurement`]). A Ctrl-click on the measurement already
    /// selected deselects it and its endpoint ([`Self::deselect_measurement`]).
    pub(crate) fn click_measurement(&mut self, measurement: MeasurementRef, click: Click) {
        if click.toggles() && self.selected_measurement() == Some(measurement) {
            self.deselect_measurement();
        } else {
            self.select_measurement(measurement);
        }
    }

    /// A click on an endpoint of a stored measurement (G1): a click selects it
    /// ([`Self::select_endpoint`]). A Ctrl-click on the endpoint already
    /// selected deselects the endpoint alone and keeps its measurement
    /// ([`Self::deselect_endpoint`]).
    pub(crate) fn click_endpoint(
        &mut self,
        measurement: MeasurementRef,
        side: EndpointSide,
        click: Click,
    ) {
        if click.toggles()
            && self.selected_measurement() == Some(measurement)
            && self.selected_endpoint == Some(side)
        {
            self.deselect_endpoint();
        } else {
            self.select_endpoint(measurement, side);
        }
    }

    /// Open the Go to Point dialog, prefilled with the selected point's ID.
    ///
    /// The one entry point for all three ways in (the Go menu, Ctrl/Cmd+G, the
    /// Track View's button), so none of them can forget the prefill —
    /// which is what makes the dialog double as a place to read or copy the
    /// current point's ID rather than only to type a new one.
    pub(crate) fn open_goto_point(&mut self) {
        let prefill = goto_point::selected_point_id(&self.scene, self.selected_point);
        self.goto_point.open(prefill);
    }

    /// Open the Bundle Adjust dialog on `id`, with one row per camera the posed
    /// images use, each checkbox greyed where that camera's model cannot
    /// release it, and the spline coefficient counts the node holds shown
    /// beside the count.
    ///
    /// The one entry point, so whatever opens the dialog asks the same question
    /// about the same node.
    pub(crate) fn open_bundle_adjust(&mut self, id: ReconId) {
        let Some(node) = self.node(id) else { return };
        let label = node.label.clone();
        let gates = crate::bundle_adjust_prompt::BundleAdjustGates::of(node.edited());
        self.bundle_adjust_prompt.ask(id, label, gates);
    }

    /// Open the Scale to Median Measurement dialog on `id`, on the unit the
    /// file declares or, where it declares none, the one most of its usable
    /// measurements are stated in (`measurement_scale_prompt::default_unit`).
    ///
    /// The one entry point, so whatever opens the dialog opens it on the same
    /// unit.
    pub(crate) fn open_measurement_scale(&mut self, id: ReconId) {
        let Some(node) = self.node(id) else { return };
        let unit = crate::measurement_scale_prompt::default_unit(node);
        self.measurement_scale_prompt.ask(id, unit);
    }

    /// Select a 3D point, and with it the reconstruction that owns it.
    ///
    /// **Selecting any point but the focused item's origin unfocuses the
    /// item**, with its `Stopped editing` row before the selection's own, and
    /// pushes no version. Every point selection gesture comes through here: a
    /// click in the 3D viewer or Image Detail, Go to Point, the wire's
    /// `select_point`, and the commit, which re-seats the item's origin on the
    /// point it wrote before selecting it and so keeps the item focused. The
    /// selection that follows the point maps after an edit assigns
    /// `selected_point` directly, and does not unfocus.
    ///
    /// A focused **measurement** item has no point for its origin, so a point
    /// selection leaves it focused unless the point is on another node: the
    /// selected point is the measurement item's to leave alone.
    pub(crate) fn select_point(&mut self, point: PointRef) {
        let leaves = match self.focused_item_kind() {
            Some(sfmtool_core::bench::ItemKind::Track) => self.focused_origin() != Some(point),
            Some(
                sfmtool_core::bench::ItemKind::Measurement
                | sfmtool_core::bench::ItemKind::Annotation,
            ) => self
                .focused_item()
                .is_some_and(|focused| focused.node != point.recon),
            None => self.focused_item().is_some(),
        };
        if leaves {
            self.leave_focused_item();
        }
        let moved = self.selected_point != Some(point);
        self.selected_point = Some(point);
        self.selected_recon = Some(point.recon);
        self.last_selected_node = Some(point.recon);
        self.selected_image = self.selected_image.filter(|i| i.recon == point.recon);
        self.selected_camera = self.selected_camera.filter(|c| c.recon == point.recon);
        self.keep_measurement_or_annotation_in(|recon| recon == point.recon);
        if moved {
            let id = self
                .node(point.recon)
                .map(|node| crate::scene::point_id(node, point.index()))
                .unwrap_or_else(|| format!("#{}", point.index()));
            self.action_log
                .record_run(Kind::Selection, "point", format!("Selected point {id}"));
        }
    }

    /// Look up a loaded node by id.
    pub(crate) fn node(&self, id: ReconId) -> Option<&SceneNode> {
        node_by_id(&self.scene, id)
    }

    /// Where `id` sits in [`AppState::scene`], or [`NOT_LOADED`] when it has
    /// been closed since the id was taken.
    ///
    /// The index rather than the node, for the operations that go on to borrow
    /// the node mutably or to read other fields of the state beside it.
    pub(crate) fn node_index(&self, id: ReconId) -> Result<usize, String> {
        self.scene
            .iter()
            .position(|n| n.id == id)
            .ok_or_else(|| NOT_LOADED.to_string())
    }

    /// The scene and the log at once.
    ///
    /// A split borrow, for the two callers that write a node's display state
    /// and record what they wrote in the same breath — the Scene panel's eyes
    /// and tint, and the MCP `set_reconstruction_display` tool. Going through
    /// `&mut self` twice would borrow the whole state twice.
    pub(crate) fn scene_and_log(&mut self) -> (&mut [SceneNode], &mut ActionLog) {
        (&mut self.scene, &mut self.action_log)
    }

    /// What the viewport status line shows: the text of the most recent
    /// non-query Action Log entry, prefixed `MCP: ` when an agent took it, or
    /// nothing when an agent took it and [`AppState::show_mcp_status_line`]
    /// is off.
    ///
    /// Derived rather than stored, so a successful action cannot leave a stale
    /// error on screen and a refusal cannot go unreported. See
    /// [`crate::action_log::ActionLog::status_line`].
    pub(crate) fn status_message(&self) -> Option<String> {
        self.action_log.status_line(self.show_mcp_status_line)
    }

    /// The selected image's local index, when it belongs to `recon`.
    pub(crate) fn selected_image_in(&self, recon: ReconId) -> Option<usize> {
        self.selected_image?.index_in(recon)
    }

    /// The selected point's local index, when it belongs to `recon`.
    pub(crate) fn selected_point_in(&self, recon: ReconId) -> Option<usize> {
        self.selected_point?.index_in(recon)
    }

    /// Set both hover fields from the panel that has the pointer: the hover it
    /// produces, and `None` for the one it does not (G6 of
    /// `specs/gui/interaction-rules.md`). Every panel that produces a hover
    /// writes the fields through this, and only while it has the pointer.
    pub(crate) fn own_hover(&mut self, image: Option<ImageRef>, point: Option<PointRef>) {
        self.hovered_image = image;
        self.hovered_point = point;
        self.hover_owned = true;
    }

    /// Own the hover without writing it: the 3D view, while the pointer is
    /// over its viewport, whose GPU pick read-back writes the two fields after
    /// the dock pass.
    pub(crate) fn keep_hover(&mut self) {
        self.hover_owned = true;
    }

    /// Forget the hovered image and point when no panel owned the hover in
    /// this frame's dock pass, and start the next pass unowned.
    ///
    /// Each panel that produces a hover writes the two fields only while it
    /// has the pointer, so with the pointer in a panel that produces none
    /// (Edit History, Action Log, Background Tasks), on the 3D view's HUD, on a
    /// tab bar, or off the window (where egui has no pointer, as after an
    /// agent's `hover` with `leave: true`), no panel would clear them, and the
    /// highlight of whatever was last under it would stay in every panel that
    /// draws one. Called after the dock's panels have drawn, once a frame.
    pub(crate) fn forget_unowned_hover(&mut self) {
        if !std::mem::take(&mut self.hover_owned) {
            self.hovered_image = None;
            self.hovered_point = None;
        }
    }

    /// The hovered image's local index, when it belongs to `recon`.
    pub(crate) fn hovered_image_in(&self, recon: ReconId) -> Option<usize> {
        self.hovered_image?.index_in(recon)
    }

    /// The images of `recon` a histogram marks the bins of: the selected one
    /// and the hovered one.
    pub(crate) fn highlighted_images(&self, recon: ReconId) -> crate::histogram::Highlight {
        crate::histogram::Highlight {
            selected: self.selected_image_in(recon),
            hovered: self.hovered_image_in(recon),
        }
    }

    /// The points of `recon` a histogram marks the bins of: the selected one
    /// and the hovered one.
    pub(crate) fn highlighted_points(&self, recon: ReconId) -> crate::histogram::Highlight {
        crate::histogram::Highlight {
            selected: self.selected_point_in(recon),
            hovered: self.hovered_point_in(recon),
        }
    }

    /// The hovered point's local index, when it belongs to `recon`.
    pub(crate) fn hovered_point_in(&self, recon: ReconId) -> Option<usize> {
        self.hovered_point?.index_in(recon)
    }

    /// The window title for the current state: the base name alone until a file
    /// is loaded, then `"SfM Explorer - <file>"`, and with several loaded
    /// `"SfM Explorer - <first> (+N-1)"`.
    ///
    /// A first node with no file name — demo data — leaves this at the base
    /// title however many nodes follow it: it came from no file, so there is no
    /// name to show.
    ///
    /// The file name carries a leading `*` while the node showing it is not at
    /// the version its file holds. The marker sits on the *name*, and the MCP
    /// port is a suffix, so every title starts with the application's name.
    pub(crate) fn window_title(&self) -> String {
        let extra = self.scene.len().saturating_sub(1);
        let marker = match self.scene.first() {
            Some(node) if self.is_dirty(node.id) => "*",
            _ => "",
        };
        #[allow(unused_mut)]
        let mut title = match self.scene.first().and_then(|node| node.file_name()) {
            Some(name) if extra > 0 => {
                format!("{WINDOW_TITLE_BASE} - {marker}{name} (+{extra})")
            }
            Some(name) => format!("{WINDOW_TITLE_BASE} - {marker}{name}"),
            None => WINDOW_TITLE_BASE.to_string(),
        };
        // A window that another process can drive says so in its title.
        #[cfg(feature = "mcp")]
        if let Some(mcp) = &self.mcp {
            title.push_str(&format!(" [MCP :{}]", mcp.port));
        }
        title
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

/// Why [`ensure_sift_cached`] has just given nothing for `image`, which is
/// called `name`.
pub(crate) fn no_sift_features(
    cache: &HashMap<ImageRef, CachedSiftFeatures>,
    image: ImageRef,
    name: &str,
) -> String {
    if cache
        .get(&image)
        .is_some_and(|c| c.other_extraction.is_some())
    {
        format!("The .sift file of {name} is not the one the reconstruction was built from.")
    } else {
        format!("No .sift file could be read for {name}.")
    }
}

/// Get cached SIFT features for an image, loading from disk if needed.
///
/// This is a free function (not a method on `AppState`) so the caller can borrow
/// `sift_cache` mutably while simultaneously borrowing other `AppState` fields
/// (like `reconstruction`) immutably.
///
/// Reads up to `read_count` features from the `.sift` file. If a cached entry
/// exists with at least `read_count` features, returns it directly.
///
/// `None` when the file cannot be read, and when it is not the one the
/// reconstruction was built from ([`SfmrReconstruction::checked_sift_path`]),
/// whose features are not the ones the tracks index. The second is kept as an
/// entry with no features, so the frames that follow ask only for the file's
/// stamp until it changes.
///
/// `progress` names the read, and only the read: the `sift cache` phase opens
/// below the cache test and is cancelled when the read fails, so neither a hit
/// -- which is every frame after the first -- nor a missing companion leaves a
/// row under every entry the panel's frames settle.
/// `&Progress::none()` reports nothing, which is what a caller outside a frame
/// passes.
pub(crate) fn ensure_sift_cached<'a>(
    cache: &'a mut HashMap<ImageRef, CachedSiftFeatures>,
    recon: &SfmrReconstruction,
    image: ImageRef,
    read_count: usize,
    progress: &Progress<'_>,
) -> Option<&'a CachedSiftFeatures> {
    let image_idx = image.index();

    // Check if we already have enough features cached
    if cache
        .get(&image)
        .is_some_and(|c| c.other_extraction.is_none() && c.read_count >= read_count)
    {
        return cache.get(&image);
    }

    // Taken before the file is opened, so a file replaced while it is being
    // checked has another stamp and is asked again.
    let stamp = recon
        .sift_path_for_image(image_idx)
        .ok()
        .and_then(|path| photograph_requests::file_stamp(&path));
    let refused = cache.get(&image).and_then(|c| c.other_extraction);
    if refused.is_some() {
        if refused == stamp {
            return None;
        }
        // The file is gone or has been replaced, so its refusal no longer says
        // why there are no features.
        cache.remove(&image);
    }

    // Load from disk
    let mut phase = progress.phase("sift cache");
    let sift_path = match recon.checked_sift_path(image_idx) {
        Ok(path) => path,
        Err(e) => {
            log::warn!("{e}");
            phase.cancel();
            let is_other = matches!(
                &e,
                ReconstructionError::SiftRead { source, .. } if source.is_other_extraction()
            );
            if is_other && stamp.is_some() {
                cache.insert(
                    image,
                    CachedSiftFeatures {
                        positions_xy: Vec::new(),
                        affine_shapes: Vec::new(),
                        read_count: 0,
                        other_extraction: stamp,
                    },
                );
            }
            return None;
        }
    };
    // The read stops when the frame's `Progress` is cancelled; the phase is
    // what it reports.
    let sift_data =
        match sfmtool_sift_format::read_sift_partial(&sift_path, read_count, &phase.silenced()) {
            Ok(d) => d,
            Err(sfmtool_sift_format::SiftError::Cancelled(_)) => {
                phase.cancel();
                return None;
            }
            Err(e) => {
                log::warn!("{e}");
                // A read that produced nothing cached nothing, so the next frame
                // asks again: a recorded row here would land in every entry of a
                // session whose `.sift` companions are missing, saying the same
                // thing the log already said once per frame.
                phase.cancel();
                return None;
            }
        };
    progress_note!(phase, "{} features", sift_data.positions_xy.nrows());

    let n = sift_data.positions_xy.nrows();
    let mut positions_xy = Vec::with_capacity(n);
    let mut affine_shapes = Vec::with_capacity(n);
    for i in 0..n {
        positions_xy.push([
            sift_data.positions_xy[[i, 0]],
            sift_data.positions_xy[[i, 1]],
        ]);
        affine_shapes.push([
            [
                sift_data.affine_shapes[[i, 0, 0]],
                sift_data.affine_shapes[[i, 0, 1]],
            ],
            [
                sift_data.affine_shapes[[i, 1, 0]],
                sift_data.affine_shapes[[i, 1, 1]],
            ],
        ]);
    }
    cache.insert(
        image,
        CachedSiftFeatures {
            positions_xy,
            affine_shapes,
            // What was asked for, not what came back: the file gave everything
            // it has, so a later request for as much is answered from here
            // rather than reopening a file that cannot say more.
            read_count: read_count.max(n),
            other_extraction: None,
        },
    );
    cache.get(&image)
}

/// The refusal every operation gives when the node it was asked about was
/// closed after its id was taken, whichever surface asked.
pub(crate) const NOT_LOADED: &str = "That reconstruction is no longer loaded.";

/// The path image `index` of `recon` is read from, which is also the key the
/// photograph cache ([`AppState::photographs`]) keeps its tiles under: the
/// workspace directory joined with the image's name. `None` for an index the
/// image set does not have.
pub(crate) fn photograph_path(recon: &SfmrReconstruction, index: usize) -> Option<PathBuf> {
    recon
        .image_set
        .images
        .get(index)
        .map(|image| recon.workspace_dir.join(&image.name))
}

#[cfg(test)]
impl AppState {
    /// Put `image` in the photograph cache as the photograph of image
    /// `index` of node `id`, cut into tiles as the cache's decode cuts it:
    /// what a fixture whose photographs are not on disk does in place of the
    /// decode.
    pub(crate) fn insert_photograph(
        &self,
        id: ReconId,
        index: usize,
        image: sfmtool_core::camera::image::ImageU8,
    ) {
        let recon = self.node(id).expect("a loaded node").recon();
        let path = photograph_path(recon, index).expect("an image of the node");
        self.photographs.insert(&path, image);
    }

    /// The photograph cache's photograph for image `index` of node `id`,
    /// without reading anything.
    pub(crate) fn cached_photograph(
        &self,
        id: ReconId,
        index: usize,
    ) -> Option<Arc<sfmtool_core::camera::TiledPhotograph>> {
        let path = photograph_path(self.node(id)?.recon(), index)?;
        self.photographs.peek(&path)
    }

    /// Level 0 of the photograph the cache holds for image `index` of node
    /// `id`, read whole from the cache, decoding nothing: what a test that
    /// takes a photograph out of the cache puts back with `insert`.
    pub(crate) fn cached_image(
        &self,
        id: ReconId,
        index: usize,
    ) -> Option<sfmtool_core::camera::image::ImageU8> {
        let pyramid = self.cached_pyramid(id, index)?;
        let level = pyramid.level(0);
        Some(
            sfmtool_core::camera::image::ImageU8::new(
                level.width(),
                level.height(),
                level.channels(),
                level.data().to_vec(),
            )
            .expect("the data holds one byte per channel of every pixel"),
        )
    }

    /// The whole pyramid of the photograph the cache holds for image `index`
    /// of node `id`, each level read whole from the cache, decoding nothing:
    /// what a test compares a panel's pictures with.
    pub(crate) fn cached_pyramid(&self, id: ReconId, index: usize) -> Option<Arc<ImageU8Pyramid>> {
        use sfmtool_core::camera::image::{ImageU8, PyramidLevel};
        let photograph = self.cached_photograph(id, index)?;
        let path = photograph_path(self.node(id)?.recon(), index)?;
        let levels = (0..photograph.layout().levels())
            .map(|level| {
                let image = self
                    .photographs
                    .get_level(&path, level, &Progress::none())
                    .ok()?;
                let (w, h) = (image.width(), image.height());
                Some(Some(PyramidLevel {
                    image: ImageU8::new(w, h, image.channels(), image.data().to_vec())
                        .expect("the data holds one byte per channel of every pixel"),
                    origin: [0, 0],
                    full_size: [w, h],
                }))
            })
            .collect::<Option<Vec<_>>>()?;
        ImageU8Pyramid::from_regions(levels).ok().map(Arc::new)
    }
}

#[cfg(test)]
mod tests;
