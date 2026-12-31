// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The scene graph: the reconstructions the viewer has loaded, and the typed
//! references that address entities inside them.
//!
//! See `specs/gui/scene-graph.md`. All five phases of that design are in
//! place: the identity types, the node with its per-node display state, its
//! similarity transform and its tint, and a scene that holds **any number** of
//! nodes — `File > Open` appends, and the Scene Graph panel
//! ([`crate::scene_graph`]) is the control surface for them.
//!
//! ## Where refs are used, and where local indices survive
//!
//! A [`ReconId`] is never reused, so a ref can go stale but can never alias a
//! different reconstruction. That is what makes them worth threading, and it
//! draws the line for the rest of the crate:
//!
//! - Anything **stored across frames** — [`crate::state::AppState`] selection
//!   and hover, the SIFT cache, every panel-local texture cache, the
//!   camera-view target — is keyed by [`ImageRef`] / [`PointRef`] /
//!   [`CameraRef`].
//! - Anything **scoped to one call** is a plain index local to the
//!   reconstruction it was read from: panel `show` arguments, panel responses,
//!   track image lists, and the GPU uniforms. Panels take the owning
//!   [`ReconId`] alongside the reconstruction and mint refs where they need to
//!   remember something; `dock.rs` unwraps refs back to local indices on the
//!   way in.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use egui::ecolor::linear_f32_from_gamma_u8;
use sfmtool_core::{EditedReconstruction, Se3Transform, SfmrReconstruction};

use crate::annotations::edge::reading::VertexReading;
use crate::display_thumbnails::DisplayThumbnails;
use crate::document::History;

/// Source of [`ReconId`] values. Monotonic and never reset, so ids are unique
/// for the life of the process rather than merely within one `AppState`.
static NEXT_RECON_ID: AtomicU32 = AtomicU32::new(0);

/// Identity of one loaded reconstruction. Monotonically assigned per session,
/// never reused — so stale cache entries can never alias a new load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct ReconId(u32);

impl ReconId {
    /// Mint the next unused id. The only way to make one: ids are handed out,
    /// never chosen, which is what guarantees they are not reused.
    pub(crate) fn next() -> Self {
        Self(NEXT_RECON_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// A chosen id, for tests that need a fixture and an assertion to agree on
    /// one. Test-only on purpose: in the app, ids are handed out by
    /// [`ReconId::next`] and never picked.
    #[cfg(test)]
    pub(crate) const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }
}

/// A camera/image within a specific reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ImageRef {
    pub(crate) recon: ReconId,
    pub(crate) image: u32,
}

impl ImageRef {
    pub(crate) fn new(recon: ReconId, image: usize) -> Self {
        Self {
            recon,
            image: image as u32,
        }
    }

    /// The image index within its own reconstruction.
    pub(crate) fn index(self) -> usize {
        self.image as usize
    }

    /// This ref's local index, but only if it points into `recon`.
    pub(crate) fn index_in(self, recon: ReconId) -> Option<usize> {
        (self.recon == recon).then(|| self.index())
    }
}

/// A 3D point within a specific reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PointRef {
    pub(crate) recon: ReconId,
    pub(crate) point: u32,
}

impl PointRef {
    pub(crate) fn new(recon: ReconId, point: usize) -> Self {
        Self {
            recon,
            point: point as u32,
        }
    }

    /// The point index within its own reconstruction.
    pub(crate) fn index(self) -> usize {
        self.point as usize
    }

    /// This ref's local index, but only if it points into `recon`.
    pub(crate) fn index_in(self, recon: ReconId) -> Option<usize> {
        (self.recon == recon).then(|| self.index())
    }
}

/// A camera intrinsics record within a specific reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct CameraRef {
    pub(crate) recon: ReconId,
    pub(crate) camera: u32,
}

impl CameraRef {
    pub(crate) fn new(recon: ReconId, camera: usize) -> Self {
        Self {
            recon,
            camera: camera as u32,
        }
    }

    /// The camera index within its own reconstruction.
    pub(crate) fn index(self) -> usize {
        self.camera as usize
    }

    /// This ref's local index, but only if it points into `recon`.
    pub(crate) fn index_in(self, recon: ReconId) -> Option<usize> {
        (self.recon == recon).then(|| self.index())
    }
}

/// One entry of the per-node tint palette: a display name and its color.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TintColor {
    /// What the `Tint ▸` menu calls it.
    pub(crate) name: &'static str,
    pub(crate) rgb: [u8; 3],
}

/// The colors a node can be tinted with.
///
/// The Okabe–Ito qualitative palette (Okabe & Ito, *Color Universal Design*,
/// 2002 — <https://jfly.uni-koeln.de/color/>), which is designed to stay
/// mutually distinguishable under the common forms of color blindness. Its
/// eighth entry, black, is left out: a black tint is not an identity color but
/// a way to make a node vanish into this viewer's dark background, and the eye
/// toggle already does that honestly.
///
/// A fixed set rather than a free color picker (the spec's open question,
/// settled here): the job of a tint is *telling two nodes apart*, which a
/// pre-vetted mutually-distinguishable set does by construction and a picker
/// leaves to the user — who can, and eventually will, pick two blues.
///
/// A `static` rather than a `const` so `&TINT_PALETTE[i]` is a real `'static`
/// reference for a runtime index; [`NodeTint`] stores one.
pub(crate) static TINT_PALETTE: [TintColor; 7] = [
    TintColor {
        name: "Orange",
        rgb: [230, 159, 0],
    },
    TintColor {
        name: "Sky Blue",
        rgb: [86, 180, 233],
    },
    TintColor {
        name: "Bluish Green",
        rgb: [0, 158, 115],
    },
    TintColor {
        name: "Yellow",
        rgb: [240, 228, 66],
    },
    TintColor {
        name: "Blue",
        rgb: [0, 114, 178],
    },
    TintColor {
        name: "Vermillion",
        rgb: [213, 94, 0],
    },
    TintColor {
        name: "Reddish Purple",
        rgb: [204, 121, 167],
    },
];

/// The **failure colour**: a saturated red in which the camera model
/// proposal's preview draws a finite point that the proposed camera's
/// retriangulation turns into a direction, mixed in by the preview's blend.
///
/// Not in [`TINT_PALETTE`], whose nearest entry is Vermillion, and it replaces
/// a node's tint for these points, so a node tinted Vermillion still shows its
/// failures. Mirrored, as its linear value, by `FAILURE_COLOR` in
/// `shaders/common.wgsl`, which a pipeline test checks against this. See
/// `specs/gui/edits/switch-camera-model.md` § "The preview".
pub(crate) const FAILURE_RGB: [u8; 3] = [235, 30, 30];

/// The color a **selected camera's sibling images** are marked in: every
/// frustum whose image uses the selected intrinsics, and the same images'
/// thumbnails in the Image Browser.
///
/// Declared here, once, because two panels have to say the same thing in the
/// same color for the highlight to read as one statement about one set of
/// images — `scene_renderer::upload::frustums` packs it into the per-image
/// color buffer and `image_browser` strokes a border with it.
///
/// A violet, chosen to sit clear of the three highlights already on a frustum:
/// white (the node's own), cyan (the selected image) and orange (the selected
/// point's track). The three of them are **ranked, not mixed** — selected image
/// first, track member next, camera sibling last — so this is the color a
/// frustum keeps only when neither of the other two claims it.
pub(crate) const SIBLING_HIGHLIGHT_RGB: [u8; 3] = [170, 130, 255];

/// How far a tinted node's colors are pulled toward the tint.
///
/// The shaders composite as `mix(original, tint.rgb, tint.a)`, so this is that
/// `a`: 0 keeps the original colors (the per-recon uniform block's stated
/// convention for "no tint"), 1 flattens the node to one flat color. 0.7 is far
/// enough that a node reads as "the orange one" at a glance, and short enough
/// that photo-derived point colors keep the shading that tells you what you are
/// looking at.
pub(crate) const TINT_STRENGTH: f32 = 0.7;

/// How a node draws its points: the Scene panel's Dots/Squares/Patches
/// selector on the Points row, and `point_style` on the wire.
///
/// A point is drawn once, as its dot or as its patch, never both. Under
/// [`PointStyle::Squares`] and [`PointStyle::Patches`] a point that has no
/// patch is still drawn as a dot. The two patch styles differ only on a
/// measured patch surface: Squares draws every patch as its flat square,
/// Patches draws a measured patch as its surface. On a reconstruction with no
/// measured patch they draw the same. See `specs/gui/scene-graph.md` §
/// "Point style".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PointStyle {
    /// Every point as a round splat.
    Dots,
    /// Each point that has a patch as its flat, textured square, and every
    /// other point as a dot.
    Squares,
    /// Each point that has a patch as its patch: a measured patch surface as
    /// that surface, ray-marched, and any other patch as its flat square; every
    /// other point as a dot.
    Patches,
}

impl PointStyle {
    /// Every style, in the selector's order.
    pub(crate) const ALL: [PointStyle; 3] =
        [PointStyle::Dots, PointStyle::Squares, PointStyle::Patches];

    /// The style a node made from `recon` starts with: Patches when it
    /// carries what the patch pass draws, Dots otherwise.
    pub(crate) fn for_reconstruction(recon: &SfmrReconstruction) -> Self {
        if carries_patch_data(recon) {
            PointStyle::Patches
        } else {
            PointStyle::Dots
        }
    }

    /// The name on the wire: `"dots"`, `"squares"` or `"patches"`.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            PointStyle::Dots => "dots",
            PointStyle::Squares => "squares",
            PointStyle::Patches => "patches",
        }
    }

    /// The style a wire name asks for, or `None` for any other string.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn from_wire_name(name: &str) -> Option<Self> {
        PointStyle::ALL
            .into_iter()
            .find(|style| style.wire_name() == name)
    }

    /// The selector's label, which the Action Log entry also uses.
    pub(crate) fn label(self) -> &'static str {
        match self {
            PointStyle::Dots => "Dots",
            PointStyle::Squares => "Squares",
            PointStyle::Patches => "Patches",
        }
    }

    /// Whether the style draws the points that have a patch as patches:
    /// Squares and Patches.
    pub(crate) fn draws_patches(self) -> bool {
        self != PointStyle::Dots
    }
}

/// Whether `recon` carries everything the patch surfel pass needs: patch
/// frames *and* the bitmaps to texture them with.
fn carries_patch_data(recon: &SfmrReconstruction) -> bool {
    let points = &recon.point_set;
    points.patch_u_halfvec_xyz.is_some()
        && points.patch_v_halfvec_xyz.is_some()
        && points.patch_bitmaps_y_x_rgba.is_some()
}

/// A node's comparison tint: its own colors, or one palette entry mixed into
/// them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum NodeTint {
    /// Draw the reconstruction's own point, thumbnail and patch colors.
    #[default]
    Original,
    /// Mix [`TINT_STRENGTH`] of this color into all of them.
    Tint(&'static TintColor),
}

impl NodeTint {
    /// The `tint_color` vec4 the shaders read: the palette colour in `rgb`,
    /// decoded from its sRGB bytes into linear light, the light the scene
    /// shaders mix in, with the strength in `a`; and all-zero, hence `a == 0`,
    /// hence "original colors", for [`NodeTint::Original`].
    pub(crate) fn to_uniform(self) -> [f32; 4] {
        match self {
            NodeTint::Original => [0.0; 4],
            NodeTint::Tint(color) => [
                linear_f32_from_gamma_u8(color.rgb[0]),
                linear_f32_from_gamma_u8(color.rgb[1]),
                linear_f32_from_gamma_u8(color.rgb[2]),
                TINT_STRENGTH,
            ],
        }
    }

    /// The tint's own color, for the Scene panel's swatch and menu. `None` when
    /// the node is drawn in its original colors.
    pub(crate) fn rgb(self) -> Option<[u8; 3]> {
        match self {
            NodeTint::Original => None,
            NodeTint::Tint(color) => Some(color.rgb),
        }
    }
}

/// One loaded reconstruction and the view state that belongs to it.
pub(crate) struct SceneNode {
    pub(crate) id: ReconId,
    /// Display label: the file stem, or `"demo"` for a test's node of a value
    /// built in memory (`SceneNode::demo`), disambiguated
    /// with `" (2)"`, `" (3)"`… when a stem is already taken (see
    /// [`unique_label`]).
    pub(crate) label: String,
    /// Source path. Every node the viewer makes has one, demo data included,
    /// which is opened from the temporary workspace it was written to
    /// ([`crate::demo_data`]); `None` only for a test's node of a value built
    /// in memory.
    ///
    /// Spelled with this platform's separator throughout, however the caller
    /// that opened or saved it spelled it ([`crate::sift_index::normalized`]),
    /// so one file has one spelling on the wire, in the Action Log and in the
    /// index-file paths formed from it.
    pub(crate) path: Option<PathBuf>,
    /// This node's reconstruction as a sequence of values with a cursor: the
    /// versions it has been through, and which one it is showing. See
    /// [`crate::document`] and `specs/gui/document-model.md`.
    ///
    /// The value is reached through [`SceneNode::edited`] and its base through
    /// [`SceneNode::recon`]; nothing outside the edit paths replaces it, so a
    /// node's identity survives every edit.
    pub(crate) history: History,

    // ── Per-node display state (Scene Graph panel) ──
    /// Master eye for the whole node. Off = nothing of it is drawn.
    pub(crate) visible: bool,
    /// Whether pointer interaction (hover + click pick) in the 3D viewport
    /// reaches this node. Off = display-only: it still renders and occludes,
    /// Alt+click depth targeting still works on it, and it can still be
    /// selected from the Scene panel — it just stops capturing picks.
    pub(crate) interactive: bool,
    /// Group eye: the node's 3D points, in whichever [`PointStyle`] they are
    /// drawn.
    pub(crate) show_points: bool,
    /// How the node's points are drawn. Set from the file when the node is
    /// made ([`PointStyle::for_reconstruction`]) and by the Scene panel's
    /// selector and the wire afterwards. An edit that removes the patch data
    /// leaves it alone, and Patches then draws every point as a dot.
    pub(crate) point_style: PointStyle,
    /// Group eye: the node's camera frustums and image quads.
    ///
    /// Named for what it draws: a `.sfmr` *image* is the posed view a frustum
    /// and its quad stand for, while a *camera* is the intrinsics record any
    /// number of images can share.
    pub(crate) show_camera_images: bool,
    /// Sub-toggle of [`SceneNode::show_points`]: the `w = 0` directions.
    pub(crate) show_points_at_infinity: bool,
    /// Comparison tint: a color mixed into everything this node draws, so two
    /// reconstructions sharing one space can be told apart at a glance. Set
    /// from the Scene panel's `Tint ▸` menu.
    ///
    /// Display state like the eyes: it never touches the reconstruction, and it
    /// is deliberately powerless over the highlight colors — selection, hover
    /// and the track orange stay themselves (see the shaders).
    pub(crate) tint: NodeTint,

    /// The thumbnails this node draws, or `None` when it has none to draw.
    ///
    /// The node's, not the value's: the file's own column when it carries
    /// one, otherwise the rows the open built from the `.sift` files and the
    /// photographs, keyed by image name so one column serves every version. Never written into an `ImageSet`, so
    /// nothing drawn here can reach a save. See [`crate::display_thumbnails`].
    pub(crate) display_thumbnails: Option<Arc<DisplayThumbnails>>,
    /// The measurement readings of the last version they were asked for,
    /// keyed by that version's document serial
    /// ([`SceneNode::measurement_readings`]). A version never changes, so a
    /// reading taken once holds for as long as the cursor stays on a version
    /// sharing that document half.
    measurement_readings: MeasurementReadingsCache,
    /// The live readings of the last measurement item they were asked for,
    /// keyed by the item value and the version's document serial
    /// ([`SceneNode::item_reading`]), which Annotation View and the drawing of
    /// the focused item share.
    item_reading: ItemReadingCache,
    /// The readings of every stored edge's vertices, of the last version they
    /// were asked for, keyed as [`Self::measurement_readings`] is
    /// ([`SceneNode::edge_readings`]).
    edge_readings: EdgeReadingsCache,
    /// The readings of the last edge item they were asked for, keyed as
    /// [`Self::item_reading`] is ([`SceneNode::edge_item_readings`]).
    edge_item_readings: EdgeItemReadingsCache,
    /// Why each op asked about cannot run on the version this node shows
    /// ([`crate::state::edits::op_refusal`]).
    pub(crate) op_refusals: crate::state::edits::OpRefusals,
    /// How many times [`SceneNode::item_reading`] has resolved, for the tests
    /// that the cache is shared.
    #[cfg(test)]
    item_resolutions: std::sync::atomic::AtomicUsize,
}

/// [`SceneNode`]'s cache of the measurement readings of one version.
type MeasurementReadingsCache = std::sync::Mutex<
    Option<(
        crate::document::VersionSerial,
        Arc<crate::annotations::distance::MeasurementReadings>,
    )>,
>;

/// [`SceneNode`]'s cache of one measurement item's live readings.
type ItemReadingCache = std::sync::Mutex<
    Option<(
        Arc<sfmtool_core::bench::EditableMeasurement>,
        crate::document::VersionSerial,
        Arc<crate::annotations::distance::ItemReading>,
    )>,
>;

/// [`SceneNode`]'s cache of the readings of one version's stored edges.
type EdgeReadingsCache =
    std::sync::Mutex<Option<(crate::document::VersionSerial, Arc<Vec<Vec<VertexReading>>>)>>;

/// [`SceneNode`]'s cache of the readings of one edge item's vertices.
type EdgeItemReadingsCache = std::sync::Mutex<
    Option<(
        Arc<sfmtool_core::bench::EditableAnnotation>,
        crate::document::VersionSerial,
        Arc<Vec<VertexReading>>,
    )>,
>;

impl SceneNode {
    /// A node for `recon`, labeled `label` and sourced from `path`.
    fn new(label: String, path: Option<PathBuf>, recon: SfmrReconstruction) -> Self {
        let display_thumbnails = DisplayThumbnails::embedded(&recon);
        let point_style = PointStyle::for_reconstruction(&recon);
        let history = History::new(recon, format!("Opened {label}"));
        Self {
            id: ReconId::next(),
            label,
            path,
            history,
            visible: true,
            interactive: true,
            show_points: true,
            point_style,
            show_camera_images: true,
            show_points_at_infinity: true,
            tint: NodeTint::Original,
            display_thumbnails,
            measurement_readings: std::sync::Mutex::new(None),
            item_reading: std::sync::Mutex::new(None),
            edge_readings: std::sync::Mutex::new(None),
            edge_item_readings: std::sync::Mutex::new(None),
            op_refusals: Default::default(),
            #[cfg(test)]
            item_resolutions: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// The measurement readings of the version this node shows: every stored
    /// measurement's endpoints resolved against it, computed the first time a
    /// version is asked for and kept after that, so the Scene tree's rows,
    /// Annotation View and the wire share one resolution per version.
    pub(crate) fn measurement_readings(
        &self,
    ) -> Arc<crate::annotations::distance::MeasurementReadings> {
        let serial = self.history.current_version().document_serial;
        let mut cache = self
            .measurement_readings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((at, readings)) = cache.as_ref() {
            if *at == serial {
                return Arc::clone(readings);
            }
        }
        let readings = Arc::new(crate::annotations::distance::MeasurementReadings::of(
            self.edited(),
        ));
        *cache = Some((serial, Arc::clone(&readings)));
        readings
    }

    /// The live readings of measurement item `item` against the version this
    /// node shows ([`crate::annotations::distance::item_reading`]), resolved when the
    /// item value or the version's document serial differs from the last ones
    /// asked for and kept after that, so Annotation View's edited mode and
    /// every view drawing the focused item share one resolution. A step on the
    /// item replaces its `Arc`, and an edit of the reconstruction moves the
    /// serial, so either reads it again.
    pub(crate) fn item_reading(
        &self,
        item: &Arc<sfmtool_core::bench::EditableMeasurement>,
    ) -> Arc<crate::annotations::distance::ItemReading> {
        let serial = self.history.current_version().document_serial;
        let mut cache = self
            .item_reading
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((held, at, reading)) = cache.as_ref() {
            if Arc::ptr_eq(held, item) && *at == serial {
                return Arc::clone(reading);
            }
        }
        #[cfg(test)]
        self.item_resolutions
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let reading = Arc::new(crate::annotations::distance::item_reading(
            self.edited(),
            item,
        ));
        *cache = Some((Arc::clone(item), serial, Arc::clone(&reading)));
        reading
    }

    /// What each vertex of each stored edge of the version this node shows
    /// reads, computed the first time a version is asked for and kept after
    /// that, so Annotation View and the wire share one resolution per version.
    pub(crate) fn edge_readings(&self) -> Arc<Vec<Vec<VertexReading>>> {
        let serial = self.history.current_version().document_serial;
        let mut cache = self
            .edge_readings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((at, readings)) = cache.as_ref() {
            if *at == serial {
                return Arc::clone(readings);
            }
        }
        let readings = Arc::new(crate::annotations::edge::reading::stored_readings(
            self.edited(),
        ));
        *cache = Some((serial, Arc::clone(&readings)));
        readings
    }

    /// What each vertex of the edge item `item` reads against the version this
    /// node shows, read again when the item or the version's document differs
    /// from the last asked for, as [`Self::item_reading`] is.
    pub(crate) fn edge_item_readings(
        &self,
        item: &Arc<sfmtool_core::bench::EditableAnnotation>,
    ) -> Arc<Vec<VertexReading>> {
        let serial = self.history.current_version().document_serial;
        let mut cache = self
            .edge_item_readings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((held, at, readings)) = cache.as_ref() {
            if Arc::ptr_eq(held, item) && *at == serial {
                return Arc::clone(readings);
            }
        }
        let readings = Arc::new(crate::annotations::edge::reading::item_readings(
            self.edited(),
            item,
        ));
        *cache = Some((Arc::clone(item), serial, Arc::clone(&readings)));
        readings
    }

    /// How many times [`SceneNode::item_reading`] has resolved an item.
    #[cfg(test)]
    pub(crate) fn item_resolutions(&self) -> usize {
        self.item_resolutions
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A node for a reconstruction read from `path`, labeled with its file stem
    /// and keeping `path` spelled with this platform's separator.
    pub(crate) fn from_path(path: &Path, recon: SfmrReconstruction) -> Self {
        Self::new(
            label_for_path(path),
            Some(crate::sift_index::normalized(path)),
            recon,
        )
    }

    /// A node labelled `demo` that came from no file, for the tests that want
    /// a node of a value built in memory, such as `SfmrReconstruction::demo`'s
    /// sphere.
    #[cfg(test)]
    pub(crate) fn demo(recon: SfmrReconstruction) -> Self {
        Self::new("demo".to_string(), None, recon)
    }

    /// The directory holding the node's file, made absolute against the
    /// current directory, or `None` for a node with no path.
    ///
    /// A path given on the command line keeps its components as typed, so it
    /// can be a bare file name, whose directory part is empty, or relative,
    /// which the Windows native dialog does not open in; the absolute
    /// directory is the one either names.
    pub(crate) fn file_directory(&self) -> Option<PathBuf> {
        let path = std::path::absolute(self.path.as_deref()?).ok()?;
        path.parent().map(Path::to_path_buf)
    }

    /// The file name shown in the window title, or `None` for a node with no
    /// path.
    pub(crate) fn file_name(&self) -> Option<String> {
        let path = self.path.as_ref()?;
        Some(
            path.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string()),
        )
    }

    /// Whether the cursor is somewhere other than the version the disk holds --
    /// what the window title's and the Scene row's `*` marker mean, and what
    /// closing asks about.
    ///
    /// A node is **not** dirty until something is done to it: the disk serial
    /// starts on its first version, and a file nobody has touched is not
    /// unsaved work. The first edit moves the cursor off that version and the
    /// marker appears, and a save moves the disk serial to meet it.
    ///
    /// The question is about the version's **document** half, so a run of bench
    /// steps over a saved value leaves the node clean
    /// ([`crate::document::History::is_dirty`]).
    pub(crate) fn is_dirty(&self) -> bool {
        self.history.is_dirty()
    }

    /// The value this node is showing: its current base plus that version's
    /// point edits.
    pub(crate) fn edited(&self) -> &EditedReconstruction {
        self.history.current()
    }

    /// The **base** of the value this node is showing.
    ///
    /// The read path for everything addressed by an index the overlay keeps
    /// stable: an image, a camera, one point, one point's track, a column's
    /// presence. A point edit never writes through it, so two versions in a run
    /// of point edits hand back the same `&SfmrReconstruction`, which is what
    /// [`crate::scene_renderer::SceneRenderer`] keys its uploads on.
    ///
    /// It does **not** answer how many points the node has, nor which of them
    /// are still there: those are [`SceneNode::point_count`] and
    /// [`SceneNode::is_point_deleted`], which read the overlay.
    pub(crate) fn recon(&self) -> &SfmrReconstruction {
        &self.history.current().base
    }

    /// The base of the value this node is showing, mutably.
    ///
    /// Test-only, for the fixtures that build a node and then adjust the
    /// reconstruction under it. It reaches the base through
    /// [`std::sync::Arc::get_mut`], which yields nothing once a second version
    /// shares the base -- so it can only be used on a node that has not been
    /// edited, and a write through a shared base panics here rather than being
    /// seen by another version. `Arc::make_mut` is deliberately not used: it
    /// would make the base copy-on-write, which is the one thing the value
    /// model forbids.
    #[cfg(test)]
    pub(crate) fn recon_mut(&mut self) -> &mut SfmrReconstruction {
        std::sync::Arc::get_mut(&mut self.history.current_mut().base)
            .expect("a node whose base another version already shares is not a fixture")
    }

    /// How many points the node holds, through the overlay. O(1).
    pub(crate) fn point_count(&self) -> usize {
        self.history.current().point_count()
    }

    /// How many images the node holds. The overlay never edits the image set,
    /// so this is the base's count.
    pub(crate) fn image_count(&self) -> usize {
        self.history.current().image_count()
    }

    /// Whether `index` names a point this version has deleted.
    pub(crate) fn is_point_deleted(&self, index: u32) -> bool {
        self.history.current().is_deleted(index)
    }

    /// How many of the node's points are at infinity, through the overlay:
    /// [`EditedReconstruction::infinity_point_count`] of the version at the
    /// cursor, which is O(edits) rather than O(points).
    pub(crate) fn infinity_point_count(&self) -> usize {
        self.history.current().infinity_point_count()
    }

    /// Whether this node carries everything the patch surfel pass needs: patch
    /// frames *and* the bitmaps to texture them with.
    pub(crate) fn has_patch_data(&self) -> bool {
        carries_patch_data(self.recon())
    }

    /// Whether this node draws patches: its style is
    /// [`PointStyle::Squares`] or [`PointStyle::Patches`] and it carries the
    /// data the patch pass needs. What the HUD's Patches section is shown for.
    pub(crate) fn draws_patches(&self) -> bool {
        self.point_style.draws_patches() && self.has_patch_data()
    }

    /// The node's **display transform**: the similarity (uniform scale ·
    /// rotation · translation) mapping its native coordinates into the shared
    /// world space. Identity on load; set by `Align to…`, by the viewport's
    /// patch menu and by the wire, and returned to the identity by `Reset
    /// Transform` and by `Bake Transform`.
    ///
    /// Held on the version at the cursor, so undo and redo walk it with the
    /// value and the bench, and read-only here: every change to it is a version
    /// ([`crate::document::History::push_transform`]). It reaches the GPU as
    /// the per-recon `model` matrix and the CPU world-space paths that mirror
    /// it (track rays, bounds, camera-view entry), and never touches the
    /// [`SfmrReconstruction`] nor the `.sfmr` on disk; the bake is the one
    /// operation that writes it into the value.
    pub(crate) fn transform(&self) -> &Se3Transform {
        self.history.transform()
    }

    /// Whether this node has been moved out of its own frame — i.e. its
    /// transform is not the identity.
    ///
    /// Compared exactly rather than with a tolerance: a fit never returns an
    /// exact identity by accident, and a reset and a bake state
    /// [`Se3Transform::identity`] themselves. A patch reframe followed by a bake
    /// and the same reframe again lands on the identity only to rounding, so
    /// such a node may still report `true`; an epsilon here would cost more
    /// than that wart does.
    pub(crate) fn has_transform(&self) -> bool {
        let t = self.transform();
        t.scale != 1.0
            || t.translation != nalgebra::Vector3::zeros()
            || t.rotation != sfmtool_core::RotQuaternion::identity()
    }
}

/// The label a path alone suggests: its file stem, or the whole path when it
/// has no stem to speak of.
pub(crate) fn label_for_path(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

/// `base`, or the first free `"base (n)"` when `base` is already in the scene.
///
/// Two files of the same name in different directories are a routine way to
/// compare solver runs, so the tree has to be able to tell them apart even
/// though their stems agree.
pub(crate) fn unique_label(scene: &[SceneNode], base: &str) -> String {
    if !scene.iter().any(|n| n.label == base) {
        return base.to_string();
    }
    (2..)
        .map(|n| format!("{base} ({n})"))
        .find(|candidate| !scene.iter().any(|n| &n.label == candidate))
        .expect("the candidate sequence is infinite")
}

/// Look up a node by id.
///
/// A free function over the scene slice rather than an `AppState` method, so
/// callers can hold the node while mutating other `AppState` fields — the SIFT
/// cache, notably, which is the whole point of the split.
pub(crate) fn node_by_id(scene: &[SceneNode], id: ReconId) -> Option<&SceneNode> {
    scene.iter().find(|n| n.id == id)
}

/// The node the panels follow, given the scene and `AppState::selected_recon`.
///
/// Same split-borrow rationale as [`node_by_id`]: the scene slice and the
/// selection are passed separately so the caller keeps `&mut` access to the
/// rest of `AppState`.
pub(crate) fn selected_node(scene: &[SceneNode], selected: Option<ReconId>) -> Option<&SceneNode> {
    node_by_id(scene, selected?)
}

/// One image's pose, as every core call that projects into it takes it.
///
/// A `SfmrImage` carries the rotation and the translation apart, and the patch
/// kernels, the warps and the panels that project by hand all want the one
/// value; stating the conversion once is what keeps a panel from writing a
/// pose that differs from a kernel's by a sign.
pub(crate) fn cam_from_world(
    image: &sfmtool_core::SfmrImage,
) -> sfmtool_core::geometry::RigidTransform {
    let q = image.quaternion_wxyz.quaternion();
    sfmtool_core::geometry::RigidTransform::from_wxyz_translation(
        [q.w, q.i, q.j, q.k],
        [
            image.translation_xyz.x,
            image.translation_xyz.y,
            image.translation_xyz.z,
        ],
    )
}

/// The intrinsics image `index` of `image_set` was taken with: its camera's,
/// with the image's intrinsic adjustment applied
/// ([`ImageSet::image_intrinsics`](sfmtool_core::reconstruction::ImageSet::image_intrinsics)),
/// or `None` when the image or its camera is not in the set.
///
/// What every panel that projects into one image, casts a ray from it or reads
/// its focal or principal point reads, so the viewer draws an image through
/// the intrinsics the bundle adjustment fitted it with. Borrowed when the
/// adjustment is zero, which is every image of a file without adjustments.
pub(crate) fn image_intrinsics(
    image_set: &sfmtool_core::reconstruction::ImageSet,
    index: usize,
) -> Option<std::borrow::Cow<'_, sfmtool_core::CameraIntrinsics>> {
    let image = image_set.images.get(index)?;
    image_set.cameras.get(image.camera_index as usize)?;
    Some(image_set.image_intrinsics(index))
}

/// `camera` with `adjustment` applied, its rolling-shutter rates read on
/// `scanlines`, the scanlines setting of the camera the image belongs to:
/// what [`image_intrinsics`] gives for a camera the image set does not hold,
/// such as a camera model proposal's proposed camera. Borrowed when the
/// adjustment is zero.
///
/// `None` when `camera` cannot take the adjustment
/// ([`CameraIntrinsics::check_adjustment`](sfmtool_core::CameraIntrinsics::check_adjustment)):
/// a radial correction or rolling-shutter rates on a camera that is not
/// `SFMTOOL_PINHOLE`, or rates with no scanlines setting. A caller draws
/// nothing for that camera rather than drawing it without the correction, and
/// nothing here panics.
pub(crate) fn adjusted_intrinsics<'a>(
    camera: &'a sfmtool_core::CameraIntrinsics,
    adjustment: &sfmtool_core::IntrinsicAdjustment,
    scanlines: Option<sfmtool_core::camera::RollingShutterScanlines>,
) -> Option<std::borrow::Cow<'a, sfmtool_core::CameraIntrinsics>> {
    if adjustment.is_zero() {
        Some(std::borrow::Cow::Borrowed(camera))
    } else {
        camera.check_adjustment(adjustment, scanlines).ok()?;
        Some(std::borrow::Cow::Owned(
            camera.with_adjustment(adjustment, scanlines),
        ))
    }
}

/// What zoom-to-fit frames, in the **shared world space**: the positions of
/// finite points, and the bearings of points at infinity kept apart from them,
/// since a bearing is a unit direction and framing it as a position would
/// frame a place about one unit from the origin.
///
/// The CPU counterpart of the per-recon `model` matrix, for the framing paths
/// that work on point positions rather than on the GPU.
///
/// Read by every framing path: `Z`, the Scene panel's per-node `Zoom to Fit`,
/// the viewport's first-show framing and the MCP `set_view {fit}`
/// (`ViewportCamera::compute_fit` says what each half is used for).
#[derive(Debug, Clone, Default)]
pub(crate) struct FitPoints {
    pub(crate) positions: Vec<nalgebra::Point3<f64>>,
    pub(crate) bearings: Vec<nalgebra::Vector3<f64>>,
}

impl FitPoints {
    /// The node's live points: finite positions through its whole transform,
    /// and bearings through its rotation alone, as the renderer draws a
    /// `w = 0` point.
    pub(crate) fn of(node: &SceneNode) -> Self {
        let edited = node.edited();
        let transform = node.transform();
        let rotation = transform.rotation.as_nalgebra();
        let mut points = Self::default();
        for view in edited.live_indexes().filter_map(|i| edited.point(i)) {
            let stored = view.point();
            if stored.is_at_infinity() {
                points.bearings.push(rotation * stored.position.coords);
            } else {
                points
                    .positions
                    .push(transform.apply_to_point(&stored.position));
            }
        }
        points
    }

    /// Positions alone, for a framing that has no bearings (camera centres).
    pub(crate) fn positions(positions: Vec<nalgebra::Point3<f64>>) -> Self {
        Self {
            positions,
            bearings: Vec::new(),
        }
    }

    /// Add `other`'s points to these.
    #[cfg(feature = "mcp")]
    pub(crate) fn extend(&mut self, other: Self) {
        self.positions.extend(other.positions);
        self.bearings.extend(other.bearings);
    }

    /// Whether there is nothing to frame.
    pub(crate) fn is_empty(&self) -> bool {
        self.positions.is_empty() && self.bearings.is_empty()
    }
}

/// Where a point is drawn in the shared world space, which for a point at
/// infinity is a direction rather than a place.
pub(crate) enum WorldPoint {
    /// A finite point's position.
    At(nalgebra::Point3<f64>),
    /// A point at infinity's bearing.
    Toward(nalgebra::Vector3<f64>),
}

/// Where `point` is drawn, in the shared world space: its value in the version
/// on screen put through its node's transform. A position takes the whole
/// transform; a bearing takes only the rotation, as the renderer's `w = 0`
/// draws it, since a direction has no place to translate and scaling does not
/// change it.
///
/// What the double-click gestures that move the 3D viewport onto a point aim
/// at, and the wire's `set_view` `point` form with them. `None` for a point the
/// version no longer holds.
pub(crate) fn world_point(scene: &[SceneNode], point: PointRef) -> Option<WorldPoint> {
    let node = node_by_id(scene, point.recon)?;
    let edited = node.edited();
    let view = edited.point(point.point)?;
    let stored = view.point();
    Some(placed(
        node.transform(),
        stored.position,
        stored.is_at_infinity(),
    ))
}

/// Where the bench item at `position` on `node`'s bench is drawn, in the
/// shared world space: the track's own point (its patch's centre, wherever the
/// bench has moved it) put through the node's transform as [`world_point`]
/// puts a stored point.
///
/// What a Scene tree double-click on a Bench row moves the 3D viewport onto.
/// `None` for a cluster-stage item, which has no place in the world, for a
/// track whose observations have not been triangulated, and for a position
/// the bench does not hold.
pub(crate) fn bench_world_point(node: &SceneNode, position: usize) -> Option<WorldPoint> {
    let bench = node.history.current_bench();
    let track = bench.entries().get(position)?.item.as_track()?;
    let sfmtool_core::bench::Stage::Track(payload) = &track.stage else {
        return None;
    };
    Some(placed(
        node.transform(),
        payload.position?,
        payload.at_infinity,
    ))
}

/// `xyz`, in a node's own coordinates, put through that node's `transform`:
/// the whole transform for a place, the rotation alone for a bearing.
fn placed(transform: &Se3Transform, xyz: nalgebra::Point3<f64>, at_infinity: bool) -> WorldPoint {
    if at_infinity {
        WorldPoint::Toward(transform.rotation.as_nalgebra() * xyz.coords)
    } else {
        WorldPoint::At(transform.apply_to_point(&xyz))
    }
}

/// The centres of the node's images taken through camera `index`, in the
/// **shared world space** — the camera-row counterpart of [`FitPoints::of`].
///
/// What the Scene panel's double-click on a camera row frames. An image with no
/// pose has no centre and is left out. Empty when no posed image uses that
/// camera, which `zoom_to_fit_points` treats as nothing to frame rather than
/// as a degenerate one.
pub(crate) fn camera_world_centres(node: &SceneNode, index: usize) -> Vec<nalgebra::Point3<f64>> {
    node.recon()
        .image_set
        .images
        .iter()
        .filter(|image| image.camera_index as usize == index && image.is_posed())
        .map(|image| node.transform().apply_to_point(&image.camera_center()))
        .collect()
}

/// The images of `node` taken through the **selected** camera, as indices
/// local to it.
///
/// The set every panel marks in [`SIBLING_HIGHLIGHT_RGB`]: selecting a camera
/// is a statement about a set of images, and the rest of the viewer should say
/// which ones.
///
/// Empty in the two cases where the highlight would say nothing: no camera of
/// this node is selected, and — the interesting one — *every* image in the node
/// uses it. Highlighting the whole of a single-camera reconstruction is correct
/// and uninformative, so it is suppressed rather than drawn.
pub(crate) fn camera_sibling_images(node: &SceneNode, selected: Option<CameraRef>) -> Vec<usize> {
    let Some(index) = selected.and_then(|camera| camera.index_in(node.id)) else {
        return Vec::new();
    };
    let siblings: Vec<usize> = node
        .recon()
        .image_set
        .images
        .iter()
        .enumerate()
        .filter(|(_, image)| image.camera_index as usize == index)
        .map(|(i, _)| i)
        .collect();
    if siblings.len() == node.image_count() {
        return Vec::new();
    }
    siblings
}

/// What the viewport's top-left stats overlay reports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SceneStats {
    /// How many nodes contributed — the count the overlay leads with once it
    /// is greater than one.
    pub(crate) recons: usize,
    pub(crate) points: usize,
    pub(crate) points_at_infinity: usize,
    pub(crate) images: usize,
}

/// Whether a node is drawn at all: its own master eye, **and** the scene's solo
/// override if one is active.
///
/// The single definition of effective node visibility, and deliberately the
/// only one. Solo is a *view mode* layered over the eyes rather than a bulk edit
/// of them (`solo` names at most one node, and un-soloing restores whatever the
/// user had set), so every consumer has to compose the two the same way — the
/// draw loop and the scene bounds through the `NodeDisplay` mirror `app.rs`
/// builds from this, the stats overlay through [`visible_stats`].
///
/// Note what it is *not* the AND of: the global HUD layer toggles and the
/// per-group eyes are per-layer, applied where each layer is drawn. This is the
/// whole-node question.
pub(crate) fn is_visible(node: &SceneNode, solo: Option<ReconId>) -> bool {
    node.visible && solo.is_none_or(|id| id == node.id)
}

/// Sum the scene's entity counts over the nodes that are actually drawn.
///
/// Hidden nodes drop out entirely: the overlay describes what is on screen, and
/// a node switched off — by its own eye or by another node's solo — is not.
pub(crate) fn visible_stats(scene: &[SceneNode], solo: Option<ReconId>) -> SceneStats {
    let mut stats = SceneStats::default();
    for node in scene.iter().filter(|n| is_visible(n, solo)) {
        stats.recons += 1;
        stats.points += node.point_count();
        stats.points_at_infinity += node.infinity_point_count();
        stats.images += node.image_count();
    }
    stats
}

/// The first 8 hex characters of the content hash of the base this node is
/// showing — the part that goes into a displayed `pt3d_<hash>_<index>` id.
///
/// Computed from the value, so a node that came from no file has one exactly
/// like a node that did, and a node that has edited its way to a new base
/// reports the hash of *that* base rather than of the file it was loaded from.
/// Zero-filled only when the value cannot be hashed at all, so an id is always
/// the same shape and always parseable.
pub(crate) fn hash_prefix(node: &SceneNode) -> String {
    crate::point_ids::base_hash_prefix(node.edited()).unwrap_or_else(|| "00000000".to_string())
}

/// The hash the point ids of the version at `node`'s cursor are minted from.
///
/// [`crate::point_ids::mint`]'s choice read for the *version* rather than for
/// one point. A version whose edit brought points into existence names those
/// points by that edit's own content hash -- a point no base holds has no base
/// row to be named by -- and every other version names its points by the hash
/// of the base it is showing. So the id a caller reads off a point of this
/// version and the hash reported for the version itself are built from the same
/// digits, which is what lets an agent that has the hash write the id.
///
/// This is what `get_scene` reports as a reconstruction's `content_hash`, and
/// it is why that field is not simply [`hash_prefix`]: a point edit leaves the
/// base alone, so the base's hash says nothing about the edit, while the hash
/// the edit minted its points under is a function of the base **and** of what
/// was added to it.
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
pub(crate) fn version_hash_prefix(node: &SceneNode) -> String {
    let serial = node.history.current_version().serial;
    node.history
        .created_by(serial)
        .and_then(|created| created.hash.get(..crate::point_ids::HASH_PREFIX_LEN))
        .map(str::to_string)
        .unwrap_or_else(|| hash_prefix(node))
}

/// The copyable point id Track View shows, `pt3d_<hash>_<index>`.
///
/// Minted by [`crate::point_ids::mint`], so it names the content the point is on
/// disk in when it is in one, and the earliest content it reaches otherwise --
/// rather than a coordinate in whatever the node is showing now. Falls back to
/// the plain coordinate for a point the walk cannot name, which keeps the panel
/// showing an id of the right shape.
pub(crate) fn point_id(node: &SceneNode, point_idx: usize) -> String {
    u32::try_from(point_idx)
        .ok()
        .and_then(|index| crate::point_ids::mint(node, index))
        .unwrap_or_else(|| format!("pt3d_{}_{point_idx}", hash_prefix(node)))
}
