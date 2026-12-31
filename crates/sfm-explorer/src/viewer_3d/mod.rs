// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! 3D reconstruction viewer.
//!
//! Renders point clouds and camera frustums with orbit/pan/zoom camera
//! navigation, keyboard fly mode, and animated transitions.

/// Crate-visible because the scene renderer draws what it builds: the figure
/// is world geometry with no GPU in it, and the pass that uploads it lives in
/// [`crate::scene_renderer`].
pub(crate) mod bench_track;
/// Crate-visible because the app hands the brush's marks to the renderer and
/// applies its gesture, and the MCP surface reads and sets the tool.
pub(crate) mod brush;
mod camera;
/// Crate-visible because the MCP surface reads and writes the fields the HUD
/// draws, through the same list.
pub(crate) mod display;
pub(crate) mod edges;
mod framing;
mod hud;
mod input;
pub(crate) mod measurements;
/// Crate-visible so the overlay text builders can be asserted on directly —
/// they are the user-facing wording of the scene stats and hover lines.
pub(crate) mod overlay;
mod righting;

#[cfg(test)]
mod tests;

pub(crate) use camera::{best_fit_fov, ViewportCamera};

use eframe::egui::{self, Color32, Pos2, Rect, Sense};
use nalgebra::{Point3, UnitQuaternion, Vector3};
use sfmtool_core::{Camera, Se3Transform};

use crate::action_log::{ActionLog, Kind};
use crate::platform::GestureEvent;
use crate::scene::{ImageRef, PointRef, ReconId, SceneNode};
use crate::state::edits::PointGesture;

/// Drag/gesture zoom speed: maps pixel deltas to zoom amount.
const DRAG_ZOOM_SPEED: f64 = 0.13125;

/// Trackpad Ctrl+scroll zoom speed: maps trackpad point deltas to zoom amount.
const TRACKPAD_ZOOM_SPEED: f64 = 0.00375;

/// Mouse wheel zoom speed: maps line deltas to zoom amount.
const MOUSE_WHEEL_ZOOM_SPEED: f64 = 0.75;

/// Rotation speed of the target indicator in radians per second.
const TARGET_ROTATION_SPEED: f64 = std::f64::consts::PI / 6.0; // 30 deg/sec

/// Duration of animated camera transitions in seconds.
const CAMERA_TRANSITION_DURATION: f64 = 0.2;

/// The middle of the viewport, as a fraction of each axis, that a point must
/// already be inside for [`Viewer3D::turn_and_move_target_to`] to move to it by
/// a pan alone.
const PAN_ONLY_FRACTION: f64 = 2.0 / 3.0;

/// The middle of the viewport, as a fraction of each axis, that
/// [`Viewer3D::turn_and_move_target_to`] turns the camera to bring a point
/// inside before panning to it.
const TURN_INTO_FRACTION: f64 = 0.5;

/// The status line of a Zoom to Fit refused because a camera is held for Move
/// Camera ([`Viewer3D::zoom_to_fit_points`]), in the words `Home`'s refusal
/// uses.
pub(crate) const FIT_LOCK_REFUSAL: &str =
    "Zoom to Fit is refused while a camera is being moved; M or Enter commits, Esc cancels.";

/// The status line of a `Z` refused because the image it would look through is
/// the camera held for Move Camera: looking through it again would ease the
/// viewport back onto the stored pose and drop the move, which is `Escape`'s
/// to do. In the words `Home`'s refusal uses.
pub(crate) const LOOK_LOCK_REFUSAL: &str =
    "Z is refused while a camera is being moved; M or Enter commits, Esc cancels.";

/// Where a transition ends: position, orientation, orbit distance, and the
/// image it enters camera view through ([`Viewer3D::transition_end`]).
#[cfg(test)]
pub(crate) type TransitionEnd = (Point3<f64>, UnitQuaternion<f64>, f64, Option<ImageRef>);

/// How many aim-and-level steps the turn takes at most. Each step's error is a
/// small fraction of the last one's, so a handful is enough.
const TURN_STEPS: usize = 16;

/// Whether normalized device coordinates `ndc` are inside the middle
/// `fraction` of the viewport on both axes.
fn within(ndc: [f64; 2], fraction: f64) -> bool {
    ndc[0].abs() <= fraction && ndc[1].abs() <= fraction
}

/// Where a point on `bearing` from the camera lands in a viewport under
/// `orientation`, in normalized device coordinates (`[-1, 1]` on each axis,
/// `+y` up), or `None` when the bearing does not point in front of the camera.
/// `tan_y` is the tangent of half the vertical field of view.
///
/// A bearing rather than a point, so that a finite point (its offset from the
/// camera), a point at infinity (its direction) and a feature (the ray through
/// its pixel) are asked the same question: where a point lands depends only on
/// its direction from the camera.
fn ndc_of(
    orientation: UnitQuaternion<f64>,
    bearing: Vector3<f64>,
    tan_y: f64,
    aspect: f64,
) -> Option<[f64; 2]> {
    let in_camera = orientation * bearing;
    let depth = -in_camera.z;
    if depth <= 1e-10 {
        return None;
    }
    Some([
        in_camera.x / (depth * tan_y * aspect),
        in_camera.y / (depth * tan_y),
    ])
}

/// The orientation, level with `up`, that a camera at `start` turns to in place
/// to bring what lies on `bearing` inside the middle `fraction` of the viewport
/// on both axes, turning little more than that needs.
///
/// Each step aims the bearing at the nearest place inside that region by the
/// shortest-arc rotation, then levels the camera again, which moves it a
/// little; the steps repeat until it is inside. The levelling can leave one
/// axis a little way inside the edge rather than on it. A bearing behind the
/// camera is looked along directly, since no nearest place in the region is
/// defined for it.
///
/// A free function of the start state rather than a method on the viewport,
/// because a camera view can be framed before the viewport is there: the turn
/// that brings a feature into a photograph's view starts from that
/// photograph's pose and lens.
fn orientation_bringing_into(
    start: UnitQuaternion<f64>,
    up: Vector3<f64>,
    bearing: Vector3<f64>,
    tan_y: f64,
    aspect: f64,
    fraction: f64,
) -> UnitQuaternion<f64> {
    let mut orientation = start;
    for _ in 0..TURN_STEPS {
        let Some(ndc) = ndc_of(orientation, bearing, tan_y, aspect) else {
            return Camera::orientation_from_forward(bearing.normalize(), up);
        };
        if within(ndc, fraction) {
            break;
        }
        // Aim a little inside the edge, so that the levelling does not leave
        // the bearing just outside it.
        let edge = fraction * (1.0 - 1e-3);
        let aim = Vector3::new(
            ndc[0].clamp(-edge, edge) * tan_y * aspect,
            ndc[1].clamp(-edge, edge) * tan_y,
            -1.0,
        );
        let Some(turn) = UnitQuaternion::rotation_between(&(orientation * bearing), &aim) else {
            break;
        };
        let forward = (turn * orientation).inverse() * Vector3::new(0.0, 0.0, -1.0);
        orientation = Camera::orientation_from_forward(forward, up);
    }
    orientation
}

/// The viewport camera's whole state, as [`Viewer3D::pose`] reads it and
/// [`Viewer3D::ease_from`] eases away from.
pub(crate) struct ViewPose {
    position: Point3<f64>,
    orientation: UnitQuaternion<f64>,
    distance: f64,
    fov: f64,
    world_up: Vector3<f64>,
    camera_view: Option<CameraViewMode>,
}

/// Animated camera transition for smooth navigation.
///
/// Interpolates camera state over ~200ms using slerp (orientation) + lerp
/// (position, distance, FOV) with smoothstep easing. Used for orbit target
/// changes, zoom-to-fit, and camera view transitions.
struct CameraTransition {
    start_position: Point3<f64>,
    end_position: Point3<f64>,
    start_orientation: UnitQuaternion<f64>,
    end_orientation: UnitQuaternion<f64>,
    start_distance: f64,
    end_distance: f64,
    start_fov: f64,
    end_fov: f64,
    start_world_up: Vector3<f64>,
    end_world_up: Vector3<f64>,
    /// When the ease began, on egui's clock. `None` for one started outside a
    /// frame, by the wire, which has no clock to read: the next frame that
    /// animates it stamps its own time here, so the ease runs its whole length
    /// however long the window sat idle before that frame.
    start_time: Option<f64>,
    /// Camera view mode to activate when the transition completes.
    pending_camera_view: Option<CameraViewMode>,
    /// Whether to trigger a target flash on completion.
    flash_on_complete: bool,
}

impl CameraTransition {
    /// Returns the interpolation progress with smoothstep easing, or None if complete.
    fn progress(&self, current_time: f64) -> Option<f64> {
        let elapsed = current_time - self.start_time.unwrap_or(current_time);
        if elapsed >= CAMERA_TRANSITION_DURATION {
            return None; // transition complete
        }
        let t = elapsed / CAMERA_TRANSITION_DURATION;
        // Smoothstep: 3t² - 2t³ (ease-in/ease-out)
        Some(t * t * (3.0 - 2.0 * t))
    }
}

/// One reconstruction camera's pose in the **shared world space**, given the
/// owning node's transform: `(world-to-camera rotation, camera centre)`.
///
/// The centre is the transform applied to the stored centre; the rotation loses
/// the transform's rotation on the world side, exactly as
/// [`Se3Transform::apply_to_camera_pose`] derives it (`q' = q · conj(q_world)`).
/// The uniform scale does not touch the rotation.
pub(crate) fn transformed_pose(
    image: &sfmtool_core::SfmrImage,
    transform: &Se3Transform,
) -> (UnitQuaternion<f64>, Point3<f64>) {
    let centre = transform.apply_to_point(&image.camera_center());
    let rotation = image.quaternion_wxyz * transform.rotation.as_nalgebra().inverse();
    (rotation, centre)
}

/// Why `image` of `node` cannot be looked through, or `None` when it can.
///
/// The one check every way into camera view makes: the entries on
/// [`Viewer3D`] that take an image ask it before they compute a pose, so a
/// double-click, `Z`, a step with `,`/`.` or `[`/`]`, playback, *Move Camera*
/// and `set_view` all refuse the same images in the same words. An image whose
/// rotation or translation is not finite has no pose
/// ([`sfmtool_core::SfmrImage::is_posed`]), and a camera view through it would
/// put the viewport at NaN.
pub(crate) fn look_through_refusal(node: &SceneNode, image: ImageRef) -> Option<String> {
    let images = &node.recon().image_set.images;
    match images.get(image.index()) {
        None => Some(format!(
            "Cannot look through image {}: {} has {} images",
            image.index(),
            node.label,
            images.len()
        )),
        Some(stored) if !stored.is_posed() => Some(format!(
            "Cannot look through {}: it carries no pose",
            stored.name
        )),
        Some(_) => None,
    }
}

/// `Looking through IMG_0007.jpg` — the entry a deliberate camera-view entry
/// writes, wherever it came from (a double-click, `Z`, the Scene tree, the
/// track panel).
fn record_camera_view(log: &mut ActionLog, image: ImageRef, node: &SceneNode) {
    let name = node
        .recon()
        .image_set
        .images
        .get(image.index())
        .map(|i| i.name.as_str())
        .unwrap_or("?");
    log.record(Kind::View, format!("Looking through {name}"));
}

/// Computed end state for a camera view switch.
struct SwitchCameraViewState {
    position: Point3<f64>,
    orientation: UnitQuaternion<f64>,
    distance: f64,
    world_up: Vector3<f64>,
    camera_view: CameraViewMode,
}

/// Where entering camera view mode on one image lands the viewport camera.
///
/// [`SwitchCameraViewState`] plus a field of view: *switching* between two
/// camera views preserves the current FOV so the free-look framing survives the
/// step, while *entering* one fits the image's own intrinsics into the viewport.
struct EnterCameraViewState {
    position: Point3<f64>,
    orientation: UnitQuaternion<f64>,
    distance: f64,
    world_up: Vector3<f64>,
    fov: f64,
    camera_view: CameraViewMode,
}

/// Camera view mode state: active when viewing through a selected camera.
///
/// Stores the SfM camera's world-from-camera rotation so the background mesh
/// can be rendered with the correct relative rotation during free-look navigation.
#[derive(Clone)]
pub(crate) struct CameraViewMode {
    /// The image being viewed through (stable across selection changes). A ref
    /// rather than an index: the background image and the hidden-frustum test
    /// both key off it, and a bare index would follow a file replacement onto
    /// whatever now sits at that position.
    pub(crate) image: ImageRef,
    /// The `.sfmr` name of that image, which a version that puts the images in
    /// another order (Sort Images by Name, Delete Image) leaves the same: what
    /// `camera_lock::follow_camera_view_image` finds the image's new index by.
    pub(crate) name: String,
    /// World-from-camera rotation of the SfM camera being viewed.
    /// Used to compute the relative view rotation for the BG mesh.
    pub(crate) r_world_from_cam: UnitQuaternion<f64>,
    /// The image a camera-view step goes to, while its photograph is read:
    /// the camera stays on [`Self::image`], with its photograph, until the
    /// frame the step's photograph can be drawn, which moves both
    /// ([`Viewer3D::finish_camera_view_switch`]). Part of the mode, so
    /// whatever ends or replaces camera view drops it.
    pub(crate) switching_to: Option<SwitchTarget>,
}

impl CameraViewMode {
    /// The image camera view is on in the sequence: the one a step goes to
    /// while it waits for the photograph, and otherwise the one shown. What
    /// the next step steps from.
    pub(crate) fn target(&self) -> ImageRef {
        self.switching_to
            .as_ref()
            .map_or(self.image, |target| target.image)
    }
}

/// The image a camera-view step goes to ([`CameraViewMode::switching_to`]),
/// with its `.sfmr` name, so a version that gives the index to another image
/// before the photograph is read ends the step rather than moving the camera
/// onto that image.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SwitchTarget {
    pub(crate) image: ImageRef,
    pub(crate) name: String,
}

/// Whether `target`, the image a camera-view step goes to, is still in
/// `node` at its index under its name, and can be looked through: what a
/// step that waited for its photograph checks before the camera moves.
pub(crate) fn switch_target_holds(node: &SceneNode, target: &SwitchTarget) -> bool {
    node.id == target.image.recon
        && node
            .recon()
            .image_set
            .images
            .get(target.image.index())
            .is_some_and(|image| image.name == target.name)
        && look_through_refusal(node, target.image).is_none()
}

/// 3D viewer state and rendering.
pub(crate) struct Viewer3D {
    /// Viewport camera.
    pub(crate) camera: ViewportCamera,
    /// Whether the view has been initialized to frame the data.
    pub(crate) view_initialized: bool,
    /// Camera view mode — active when viewing through a selected camera.
    pub(crate) camera_view: Option<CameraViewMode>,
    /// The camera being moved by hand, when one is: camera view with the camera
    /// coming along. Held beside [`Viewer3D::camera_view`] because it is the
    /// same mode with one bit flipped, and it is only ever entered from it.
    /// See [`crate::camera_lock`].
    pub(crate) camera_lock: Option<crate::camera_lock::CameraLock>,
    /// Last known panel size in physical pixels, used by SceneRenderer
    /// to create offscreen textures at the correct resolution.
    pub(crate) panel_size: [u32; 2],
    /// Mouse position in texture pixels (set each frame from hover pos).
    pub(crate) hover_pixel: Option<[u32; 2]>,
    /// A rectangle of the pick buffer to read on the next frame, in texture
    /// pixels, in place of the 5×5 hover read. Taken when the copy is encoded,
    /// so a frame that wants one sets it again.
    pub(crate) pick_region_request: Option<crate::scene_renderer::PixelRect>,
    /// The region the last request read, decoded; replaced when the next
    /// request is read, and kept until then.
    pub(crate) pick_region: Option<crate::scene_renderer::PickRegion>,
    /// Whether the Alt key is currently held.
    pub(crate) alt_held: bool,
    /// Supernova effect activation level (0.0 = off, 1.0 = fully on).
    pub(crate) supernova_active: f32,
    /// Target's view-space position [x, y, z] for the supernova effect (z is positive = in front).
    pub(crate) supernova_view_pos: [f32; 3],
    /// Elapsed time for supernova wave animation (seconds).
    pub(crate) supernova_time: f32,
    /// Current rotation angle of the target indicator (radians).
    pub(crate) target_indicator_rotation: f64,
    /// Timestamp of the last target change for the flash animation.
    pub(crate) target_flash_start: Option<f64>,
    /// Whether the target indicator should be visible this frame.
    pub(crate) target_indicator_visible: bool,
    /// Flash animation radius scale (1.0 = normal, >1.0 during flash).
    pub(crate) target_indicator_radius_scale: f32,
    /// Flash animation alpha scale (1.0 = normal, >1.0 during flash).
    pub(crate) target_indicator_alpha_scale: f32,
    /// Pending click request: screen pixel position [x, y] in texture pixels.
    /// Both depth and entity pick are read back from this single click.
    pub(crate) pending_click: Option<[u32; 2]>,
    /// Whether the pending click was Alt+Click (sets orbit target from depth).
    pub(crate) pending_click_is_alt: bool,
    /// Whether the pending click was a double-click (enters camera view mode).
    pub(crate) pending_click_is_double: bool,
    /// Which of G1's clicks the pending click was, read at the click since
    /// the pick it waits on lands a frame later.
    pub(crate) pending_click_kind: crate::click::Click,
    /// Pixels per point at the time of the click request.
    pick_ppp: f32,
    /// Screen rect at the time of the click request.
    pick_rect: Rect,
    /// Whether any WASD/RF/QE fly key is currently held.
    fly_keys_held: bool,
    /// Whether a drag was initiated while fly keys were held (locks nodal pan for the drag).
    fly_drag_locked: bool,
    /// Whether the view is following a drag, set on the first frame it moves
    /// the view and cleared when no drag is in progress.
    ///
    /// The view waits for egui to rule a click out before it moves, so the
    /// frame that starts the drag applies all the motion since the press, not
    /// that frame's alone, and what was grabbed is back under the pointer.
    view_dragging: bool,
    /// Active animated camera transition (orbit target, zoom-to-fit, camera view).
    target_transition: Option<CameraTransition>,
    /// Whether the viewport HUD is expanded. Collapsed to its gear at launch,
    /// so the scene starts with the whole viewport. Never persisted across
    /// runs.
    pub(crate) hud_open: bool,
    /// Whether the HUD was opened by a click on the gear while the viewport
    /// was too small for the expanded panel. The size rule decides only
    /// whether the HUD opens on its own; an explicit click opens it at any
    /// size, and it stays open until the close button is clicked. Never
    /// persisted across runs.
    hud_opened_by_click: bool,
    /// Whether the view turns itself back to Z-up whenever it is not looking
    /// through a camera: the HUD's **Maintain Z-up**. On at launch; Q and E
    /// turn it off, since rolling the view is a request for a view that is not
    /// level. Never persisted across runs. See [`Self::right_toward_z_up`].
    pub(crate) maintain_z_up: bool,
    /// How fast [`Self::right_toward_z_up`] turned `world_up` on the last
    /// frame, in radians per second, and zero when it did not turn it. The only
    /// state the turn carries between frames.
    righting_speed: f64,
    /// Screen rect the HUD occupied on the last frame it was built — the gear
    /// when collapsed, gear plus panel when expanded. Every viewport input path
    /// that cannot rely on egui's layer arbitration (scroll, gestures, pinch)
    /// excludes it geometrically. `None` until the HUD has been built once.
    pub(crate) hud_rect: Option<Rect>,
    /// What the viewport's context menu stands on, recorded when the target
    /// of the secondary click is decided and read on every later frame the
    /// menu is laid out over -- by which time the pointer has moved off
    /// whatever the user named, and whatever the pick reports under it is
    /// somebody else's.
    menu_target: Option<MenuTarget>,
    /// A secondary click that landed off the bench figure's patch, waiting on
    /// the GPU pick at its own pixel to say which point it named, if any
    /// ([`Self::pick_read`]). `None` once that pick has been acted on.
    menu_pick: Option<MenuPick>,
    /// Where the viewport's context menu stands: the place of the secondary
    /// click that opened it.
    menu_at: Pos2,
    /// The entry chosen in the point menu, drained by `app.rs` after the
    /// frame. Opening the menu asks for nothing: a right-click selects nothing
    /// (G3 of the interaction rules).
    pub(crate) point_menu: Option<PointGesture>,
    /// Which reframe the patch menu asked for, and on which node, drained by
    /// `app.rs` after the frame as [`Self::point_menu`] is.
    pub(crate) patch_menu: Option<(ReconId, crate::display_transform::PatchReframe)>,
    /// The image menu's view of the node whose frustum the menu stands on, or
    /// is about to open on ([`Self::image_menu_node`]), set by the dock each
    /// frame; `None` with no frustum named, which closes the image menu.
    pub(crate) image_menu: Option<crate::image_menu::ImageMenu>,
    /// Which image menu entry was chosen on which image, drained by the dock
    /// after the frame and carried out through the one path the Scene tree's
    /// and the Image Browser's image menus take.
    pub(crate) image_menu_action: Option<(ImageRef, crate::image_menu::ImageMenuAction)>,
    /// The figure the focused item draws in the scene, as of the last
    /// frame this panel was shown, or `None` when there is nothing to draw.
    ///
    /// Built here rather than in the upload because the handles read the
    /// same figure, and the preview a held handle draws is this panel's.
    /// Nothing in it depends on the camera, the arrowhead's barbs turning to
    /// face the eye in the pass's shader. `app.rs` hands it to the upload each
    /// frame, which writes it only when it differs from the figure last
    /// written.
    pub(crate) bench_figure: Option<bench_track::Figure>,
    /// The camera model proposal banner's lines, set by the dock each frame
    /// from the proposal open on the selected node; empty with none open.
    pub(crate) proposal_banner: Vec<crate::camera_model_proposal::banner::BannerLine>,
    /// The focused measurement item, as the point menu's *Set Endpoint A Here*
    /// and *Set Endpoint B Here* see it, set by the dock each frame; `None` with
    /// no measurement item focused, which leaves the two entries out.
    pub(crate) endpoint_target: Option<crate::bench::annotation::distance::EndpointTarget>,
    /// Why the point menu's *New Measurement from Here* is refused on each
    /// node where it is, set by the dock each frame.
    pub(crate) measurement_start: crate::bench::annotation::distance::MeasurementStart,
    /// How many times its stored size a surfel is drawn at, `2^patch_size_log2`
    /// from the HUD, or `None` while the HUD's patch opacity is 0, where every
    /// node draws its points as dots. Set by the dock each frame; what the
    /// point menu reads the texel under the pointer against
    /// ([`Self::texel_under_pointer`]).
    pub(crate) surfel_scale: Option<f64>,
    /// The measurements this view draws, brought up to date by the dock each
    /// frame with the HUD's *Show all measurements* and built again only when
    /// what they are built from changes ([`crate::measurement_marks`]).
    pub(crate) measurements: crate::measurement_marks::MeasurementLayerCache,
    /// The edges this view draws, brought up to date as the measurements are,
    /// with their instances for the scene pass ([`edges`]).
    pub(crate) edges: edges::EdgeLayerCache,
    /// A press a mark or line of a measurement or an edge, or the off-screen
    /// indicator, holds,
    /// from the press until the button comes up. Held here for the reason
    /// [`Self::bench_drag`] is.
    pub(crate) measurement_press: Option<crate::measurement_marks::Press>,
    /// What the pointer is over among the measurements and the edges, for the
    /// hover text.
    measurement_hover: Option<crate::measurement_marks::Target>,
    /// What a click on a measurement or an edge asked of the app, drained by `dock.rs`
    /// after the frame for the reason [`Self::bench_gesture`] is.
    pub(crate) measurement_gesture: Option<crate::measurement_marks::MeasurementGesture>,
    /// The layer the measurements' instances in the scene pass were last
    /// built from, or `None` when none have been built or they were cleared.
    measurement_built: Option<std::sync::Arc<crate::measurement_marks::MeasurementLayer>>,
    /// The measurements' rings, dots and lines as the scene pass draws them,
    /// built from [`Self::measurements`] when it builds a new layer and taken
    /// by `app.rs`, which writes them into the overlay
    /// ribbon store; `None` while what the store holds is current. Nothing in
    /// them depends on the camera, so orbiting, zooming and resizing build
    /// and write nothing.
    pub(crate) measurement_upload: Option<Vec<crate::scene_renderer::OverlayInstance>>,
    /// How many times the measurements' instances have been built, for the
    /// tests that a camera move builds none.
    #[cfg(test)]
    pub(crate) measurement_builds: usize,
    /// The panel's pixels per point and the measurements' pull toward the
    /// eye through the camera of the last frame this panel was shown, which
    /// `app.rs` hands the scene pass's uniform write.
    pub(crate) overlay_view: crate::scene_renderer::OverlayView,
    /// The texture the scene pass draws those pieces into, which this panel
    /// paints over the scene texture; set by `app.rs` each frame, `None`
    /// before the renderer has made it.
    pub(crate) measurement_texture: Option<egui::TextureId>,
    /// The bench figure's handle the pointer has hold of, while it has one.
    ///
    /// Held here rather than derived each frame for the reason the Image Detail
    /// panel's is: a drag is a gesture and not a state of the pointer -- what is
    /// being dragged was decided when the button went down, and the pointer
    /// wanders off the handle the moment it starts moving.
    pub(crate) bench_drag: Option<bench_track::Drag>,
    /// What a gesture over the bench figure asked of the app, drained by
    /// `dock.rs` after the frame.
    ///
    /// Held here rather than carried out in the viewport for the reason the
    /// point menu's gesture is: both need the state mutably, and the state is
    /// borrowed out of for the whole of this call.
    pub(crate) bench_gesture: Option<bench_track::BenchGesture>,
    /// Where each of the context menu's entries was drawn on the frame just
    /// past, empty on a frame with no menu up.
    ///
    /// Recorded in the production path rather than behind a test flag, for the
    /// reason the Scene tree records its own row rects: what a headless test
    /// aims at is then the very layout the window produces, rather than a
    /// second layout built to be aimed at.
    pub(crate) menu_entry_rects: Vec<(&'static str, Rect)>,
    /// What an unmodified left drag does: navigate, or paint with the eraser
    /// brush. Navigate at launch, chosen on the tool strip, and never
    /// persisted across runs.
    pub(crate) tool: brush::Tool,
    /// The eraser brush's stroke, from the press until it is reported or
    /// cancelled. Held here for the reason [`Self::bench_drag`] is.
    pub(crate) brush_stroke: Option<brush::BrushStroke>,
    /// The points under the brush's circle before a press.
    brush_preview: brush::BrushPreview,
    /// What a released stroke asked of the app, drained by `dock.rs` after
    /// the frame for the reason [`Self::bench_gesture`] is.
    pub(crate) brush_gesture: Option<brush::BrushGesture>,
    /// How many frames this viewport has drawn, which is what the brush ages
    /// its unanswered region requests by.
    brush_frame: u64,
    /// Screen rect the tool strip occupied on the last frame it was built.
    /// Excluded from the input paths that read the pointer geometrically, as
    /// [`Self::hud_rect`] is.
    tool_strip_rect: Option<Rect>,
}

/// What the entry that stages a point's track on the bench is called, in both
/// menus that offer it and in the tests that aim at them.
///
/// The Image Detail panel's feature menu offers the same entry under the same
/// name ([`crate::image_detail`]), so the two cannot drift.
pub(crate) const EDIT_ON_BENCH_LABEL: &str = "Edit on Bench";

/// What the HUD's checkbox for [`Viewer3D::maintain_z_up`] is called, and the
/// word its Action Log entries open with, whether the checkbox or Q and E
/// changed it.
pub(crate) const MAINTAIN_Z_UP_LABEL: &str = "Maintain Z-up";

/// What the entry that re-solves one point is called, in the menu and in the
/// tests that aim at it.
pub(crate) const RETRIANGULATE_POINT_LABEL: &str = "Retriangulate Point";

/// What the patch menu's entry that adopts the patch's whole frame is called,
/// in the menu and in the tests that aim at it.
pub(crate) const SET_TO_ORIGIN_LABEL: &str = "Set to Origin";

/// What the patch menu's entry that tips the patch's normal onto `+Z` is
/// called.
pub(crate) const ALIGN_NORMAL_TO_Z_LABEL: &str = "Align Normal to Z";

/// What the patch menu's entry that moves the patch's centre to the origin is
/// called.
pub(crate) const TRANSLATE_TO_ORIGIN_LABEL: &str = "Translate to Origin";

/// What the patch menu's entry that drops the patch's centre onto `z = 0` is
/// called.
pub(crate) const TRANSLATE_TO_XY_PLANE_LABEL: &str = "Translate to XY Plane";

/// Why the patch menu's entries are greyed on a track at infinity.
const PATCH_AT_INFINITY_HINT: &str =
    "This track is at infinity: its patch is a bearing with no place, so it has no centre to move.";

/// What the viewport's context menu stands on.
#[derive(Debug, Clone, Copy, PartialEq)]
enum MenuTarget {
    /// The focused item's patch, on the node whose figure was drawn.
    Patch(ReconId),
    /// A 3D point the pick reported under the cursor, with the texel of its
    /// drawn square the cursor was over.
    Point(crate::annotations::distance::PointSpot),
    /// An image whose frustum the pick reported under the cursor.
    Image(ImageRef),
}

/// A secondary click waiting on the pick at its pixel.
///
/// The hover pick the panel is handed is the read of an earlier frame, taken
/// where the pointer was then, so a click made straight after a move would
/// name whatever was under the old place. The click is decided instead from
/// the read copied at its own pixel, as a primary click is in
/// `App::process_pick_readback`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MenuPick {
    /// The click's pixel in the pick buffer, as [`Viewer3D::hover_pixel`]
    /// counts them.
    pixel: [u32; 2],
    /// The click's place in the panel, in points: where the menu stands.
    pos: Pos2,
    /// The viewport's ray through `pos` with the camera of the click's frame,
    /// which the texel under the pointer is read from
    /// ([`Viewer3D::texel_under_pointer`]).
    ray: (Point3<f64>, Vector3<f64>),
    /// What the read at `pixel` reported, once it has arrived: the outer
    /// `None` while it has not.
    read: Option<Option<crate::scene_renderer::PickTarget>>,
}

/// A place in the panel as a pixel of the scene texture and the pick buffer.
fn texture_pixel(pos: Pos2, rect: Rect, ppp: f32) -> [u32; 2] {
    let px = ((pos.x - rect.left()) * ppp) as u32;
    let py = ((pos.y - rect.top()) * ppp) as u32;
    [px, py]
}

impl Default for Viewer3D {
    fn default() -> Self {
        Self::new()
    }
}

impl Viewer3D {
    /// Creates a new 3D viewer.
    pub(crate) fn new() -> Self {
        Self {
            camera: ViewportCamera::default(),
            view_initialized: false,
            camera_view: None,
            camera_lock: None,
            panel_size: [0, 0],
            hover_pixel: None,
            pick_region_request: None,
            pick_region: None,
            alt_held: false,
            supernova_active: 0.0,
            supernova_view_pos: [0.0, 0.0, 5.0],
            supernova_time: 0.0,
            target_indicator_rotation: 0.0,
            target_flash_start: None,
            target_indicator_visible: false,
            target_indicator_radius_scale: 1.0,
            target_indicator_alpha_scale: 1.0,
            pending_click: None,
            pending_click_is_alt: false,
            pending_click_is_double: false,
            pending_click_kind: crate::click::Click::Select,
            pick_ppp: 1.0,
            pick_rect: Rect::NOTHING,
            fly_keys_held: false,
            fly_drag_locked: false,
            view_dragging: false,
            target_transition: None,
            hud_open: false,
            hud_opened_by_click: false,
            maintain_z_up: true,
            righting_speed: 0.0,
            hud_rect: None,
            menu_target: None,
            menu_pick: None,
            menu_at: Pos2::ZERO,
            point_menu: None,
            patch_menu: None,
            image_menu: None,
            image_menu_action: None,
            bench_figure: None,
            proposal_banner: Vec::new(),
            endpoint_target: None,
            measurement_start: Default::default(),
            surfel_scale: Some(1.0),
            measurements: Default::default(),
            edges: Default::default(),
            measurement_press: None,
            measurement_hover: None,
            measurement_gesture: None,
            measurement_built: None,
            measurement_upload: None,
            #[cfg(test)]
            measurement_builds: 0,
            overlay_view: Default::default(),
            measurement_texture: None,
            bench_drag: None,
            bench_gesture: None,
            menu_entry_rects: Vec::new(),
            tool: brush::Tool::Navigate,
            brush_stroke: None,
            brush_preview: brush::BrushPreview::default(),
            brush_gesture: None,
            brush_frame: 0,
            tool_strip_rect: None,
        }
    }

    /// The viewport's context menu: right-click the focused item's patch, a
    /// point's dot or a point's own patch, or a camera frustum, and this is
    /// what opens. On a frustum it is the image menu ([`crate::image_menu`]),
    /// the one a Scene tree image row and an Image Browser thumbnail open, and
    /// it selects nothing (G3).
    ///
    /// **A right *click* opens it and a right *drag* does not.** The viewport's
    /// right-drag is its zoom, read from the raw platform button state in
    /// [`Self::handle_drag`], and that state says nothing about press and
    /// release. So the menu hangs off egui's own `clicked_by(Secondary)`, whose
    /// drag threshold is what tells a click from a drag, exactly as the Image
    /// Detail overlay's menu does, and `handle_drag` zooms only past that same
    /// threshold, so a right-click that moves a little leaves the camera.
    ///
    /// **One menu with two sets of entries**, never two popups: both would hang
    /// off the one response this panel produces, and a popup takes its identity
    /// from that response. **The patch wins**: the figure is drawn on top of
    /// the cloud, so a right-click the square covers
    /// ([`bench_track::Handles::covers`]) means the square, for the reason a
    /// primary click one of its handles catches does not reach the points
    /// under it. That is read from the click's place, so the patch menu opens
    /// on the frame the click lands.
    ///
    /// **Otherwise the point or the frustum is the one the pick at the click's
    /// own pixel reports**, which arrives through the GPU readback a frame or
    /// more after the click ([`Self::pick_read`]), so the click waits for it in
    /// [`Self::menu_pick`] and the menu opens on the frame after it arrives.
    /// The hover pick this panel is handed would not do: it was read where the
    /// pointer was on an earlier frame, and a pointer moved just before the
    /// click would open the menu on whatever was there. With the eraser brush
    /// on the viewport hovers no point, and a right-click names none.
    ///
    /// The target is latched in [`Self::menu_target`] because the entries are
    /// laid out on later frames by which time the pointer has moved. A
    /// secondary click clears it, so a menu is never left up over the last
    /// target, and no menu opens over empty space; so does the menu closing,
    /// so a point is drawn as the menu's target ([`Self::menu_point`]) only
    /// while its menu is open. Opening the menu selects nothing.
    fn show_viewport_menu(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        rect: Rect,
        busy: Option<&str>,
        bench: Option<&bench_track::BenchTrack<'_>>,
        scene: &[SceneNode],
    ) {
        // Whether the menu opens on this frame, on the target just decided.
        let mut open = false;
        if response.clicked_by(egui::PointerButton::Secondary) {
            self.menu_target = None;
            self.menu_pick = None;
            if let Some(pos) = response.interact_pointer_pos() {
                let on_patch = bench
                    .zip(self.bench_figure.as_ref())
                    .filter(|(_, figure)| {
                        bench_track::Handles::project(figure, &self.camera, rect, None).covers(pos)
                    })
                    .map(|(bench, _)| bench.node);
                if let Some(node) = on_patch {
                    self.menu_target = Some(MenuTarget::Patch(node));
                    self.menu_at = pos;
                    open = true;
                } else if self.tool == brush::Tool::Navigate {
                    self.menu_pick = Some(MenuPick {
                        pixel: texture_pixel(pos, rect, ui.ctx().pixels_per_point()),
                        pos,
                        ray: self.camera.ray_through(pos, rect),
                        read: None,
                    });
                    // An idle viewer draws nothing of its own accord, and the
                    // read the click waits on is taken by a frame.
                    ui.ctx().request_repaint();
                }
            }
        } else if response.clicked() {
            // A primary click is a new gesture, and the menu it would have
            // opened is not wanted any more.
            self.menu_pick = None;
        }
        if let Some(MenuPick {
            read: Some(pick),
            pos,
            ray,
            ..
        }) = self.menu_pick
        {
            self.menu_pick = None;
            if let Some(crate::scene_renderer::PickTarget::Point(point)) = pick {
                // The texel is read along the click's own ray: the pointer
                // may have moved since, and the entries are chosen later
                // still.
                let texel = self.texel_under_pointer(scene, point, ray);
                self.menu_target =
                    Some(MenuTarget::Point(crate::annotations::distance::PointSpot {
                        point,
                        texel,
                    }));
                self.menu_at = pos;
                open = true;
            } else if let Some(crate::scene_renderer::PickTarget::Image(image)) = pick {
                // A right-click selects nothing (G3); the menu stands on
                // the image the frustum names.
                self.menu_target = Some(MenuTarget::Image(image));
                self.menu_at = pos;
                open = true;
            }
        }
        self.menu_entry_rects.clear();
        let shown = match self.menu_target {
            None => false,
            Some(MenuTarget::Point(spot)) => {
                self.show_point_entries(response, open, spot, busy, scene)
            }
            Some(MenuTarget::Patch(node)) => {
                // The patch as it stands now. A menu left up across an undo that
                // took the patch away has nothing to stand on, and closes.
                let patch_frame = bench
                    .filter(|bench| bench.node == node)
                    .and_then(|bench| bench_track::patch_frame_of(bench.track));
                match patch_frame {
                    Some(patch_frame) => {
                        let refusal = busy.map(str::to_string).or_else(|| {
                            (patch_frame.w == 0.0).then(|| PATCH_AT_INFINITY_HINT.to_string())
                        });
                        self.show_patch_entries(response, open, node, refusal.as_deref())
                    }
                    None => false,
                }
            }
            Some(MenuTarget::Image(image)) => {
                // The image as it stands now. A menu left up across a close of
                // its node, or an undo that took the image away, has nothing to
                // stand on, and closes.
                let exists = crate::scene::node_by_id(scene, image.recon)
                    .is_some_and(|node| image.index() < node.recon().image_set.images.len());
                match self.image_menu.take().filter(|_| exists) {
                    Some(menu) => {
                        let shown = self.show_image_entries(response, open, image, &menu);
                        self.image_menu = Some(menu);
                        shown
                    }
                    None => false,
                }
            }
        };
        // A menu that has closed, on a choice, a click elsewhere or Escape,
        // stands on nothing, so its point is no longer drawn as its target.
        if !shown {
            self.menu_target = None;
        }
    }

    /// The point the viewport's context menu is open on, or `None` while no
    /// point's menu is open.
    ///
    /// The viewport draws it with the hover highlight while the menu is open,
    /// which is what shows which of many close points the entries act on: a
    /// right-click selects nothing (G3 of the interaction rules).
    pub(crate) fn menu_point(&self) -> Option<PointRef> {
        match self.menu_target {
            Some(MenuTarget::Point(spot)) => Some(spot.point),
            Some(MenuTarget::Patch(_) | MenuTarget::Image(_)) | None => None,
        }
    }

    /// The point the scene pass draws with the hover highlight: the point the
    /// open menu stands on ([`Self::menu_point`]), else `hovered`, and neither
    /// when it is `selected`, which the selection highlight already marks.
    pub(crate) fn hover_highlight(
        &self,
        hovered: Option<PointRef>,
        selected: Option<PointRef>,
    ) -> Option<PointRef> {
        self.menu_point()
            .or(hovered)
            .filter(|point| selected != Some(*point))
    }

    /// The node whose image menu the viewport needs on this frame: the one
    /// whose frustum the menu stands on, or whose frustum the pick at a
    /// secondary click's pixel has just named, so the menu can open on it.
    /// The dock sets [`Self::image_menu`] from it before the frame.
    pub(crate) fn image_menu_node(&self) -> Option<ReconId> {
        match self.menu_target {
            Some(MenuTarget::Image(image)) => Some(image.recon),
            _ => self.menu_pick.and_then(|waiting| match waiting.read {
                Some(Some(crate::scene_renderer::PickTarget::Image(image))) => Some(image.recon),
                _ => None,
            }),
        }
    }

    /// The image menu on `image`, laid out by [`crate::image_menu::show`], the
    /// function every place that has the menu calls, so they offer one menu
    /// (G8).
    ///
    /// Clicking a greyed entry to read why leaves the menu up, as it does on a
    /// Scene tree image row and an Image Browser thumbnail. Returns whether
    /// the menu is shown on this frame.
    fn show_image_entries(
        &mut self,
        response: &egui::Response,
        open: bool,
        image: ImageRef,
        menu: &crate::image_menu::ImageMenu,
    ) -> bool {
        let mut rects = Vec::with_capacity(crate::image_menu::ENTRIES.len());
        let shown = crate::context_menu::once_decided(response, open, self.menu_at)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
                let chosen = crate::image_menu::show(ui, image.index(), menu, &mut |key, entry| {
                    let label = crate::image_menu::ENTRIES
                        .iter()
                        .find(|(k, _)| *k == key)
                        .map_or(key, |(_, label)| *label);
                    rects.push((label, entry.rect));
                });
                if let Some(action) = chosen {
                    self.image_menu_action = Some((image, action));
                }
            });
        self.menu_entry_rects = rects;
        shown.is_some()
    }

    /// The pixel the next frame's 5×5 depth and pick read is copied at: a
    /// secondary click's while it waits on its pick ([`Self::menu_pick`]),
    /// otherwise the pointer's ([`Self::hover_pixel`]).
    ///
    /// The click's pixel goes first so that the read it waits on is taken on
    /// the next frame however the pointer has moved since.
    pub(crate) fn readback_pixel(&self) -> Option<[u32; 2]> {
        self.menu_pick
            .filter(|waiting| waiting.read.is_none())
            .map(|waiting| waiting.pixel)
            .or(self.hover_pixel)
    }

    /// Whether a secondary click is waiting on its pick, or has it and has not
    /// yet opened its menu on it. An agent's right `click` waits this out
    /// before its reply, so the reply lists the menu the click opened.
    pub(crate) fn awaits_menu_pick(&self) -> bool {
        self.menu_pick.is_some()
    }

    /// The 5×5 read copied at `pixel` reported `pick`: the entity under it,
    /// with a point this version deleted already taken out.
    ///
    /// A secondary click waiting on the read at its own pixel takes it, and
    /// its menu opens on the next frame ([`Self::show_viewport_menu`]). A read
    /// copied anywhere else is the hover's, and says nothing about the click.
    pub(crate) fn pick_read(
        &mut self,
        pixel: [u32; 2],
        pick: Option<crate::scene_renderer::PickTarget>,
    ) {
        if let Some(waiting) = self
            .menu_pick
            .as_mut()
            .filter(|waiting| waiting.read.is_none() && waiting.pixel == pixel)
        {
            waiting.read = Some(pick);
        }
    }

    /// The texel of `point`'s patch the pointer was over, where the point is
    /// drawn as its surfel: the viewport's `ray` through the pointer, taken
    /// back through the node's display transform, met with the surfel's square
    /// at [`Self::surfel_scale`], or in the Patches style with the measured
    /// surface drawn there ([`crate::annotations::distance::texel_under_ray`]).
    ///
    /// `None` where the point is drawn as a dot (the node's style is Dots, it
    /// has no patch bitmaps to draw surfels with, its points are hidden, the
    /// patch opacity is 0, or the point's own frame or bitmap row is empty,
    /// which the upload packs no surfel for), or the ray misses the square,
    /// sees its back or grazes its plane: the menu's measurement entries then
    /// take the point's reference pixel. A point past the atlas's GPU limits
    /// is drawn as a dot too and is not caught here.
    fn texel_under_pointer(
        &self,
        scene: &[SceneNode],
        point: PointRef,
        (origin, direction): (Point3<f64>, Vector3<f64>),
    ) -> Option<[f64; 2]> {
        let scale = self.surfel_scale?;
        let node = crate::scene::node_by_id(scene, point.recon)?;
        if !(node.show_points && node.draws_patches()) {
            return None;
        }
        let view = node.edited().point(point.point)?;
        // The upload's own rule for which points get a surfel
        // (`patch_frame_is_stored` and `patch_bitmap_is_stored`): a point
        // with an empty bitmap row is drawn as its dot.
        if !view
            .patch_bitmap()
            .is_some_and(sfmtool_core::reconstruction::patch_bitmap_is_stored)
        {
            return None;
        }
        let patch_frame = view.patch_frame()?;
        // In the Patches style a measured patch is drawn as its surface,
        // marched over the codes the upload stores for it.
        let surface = (node.point_style == crate::scene::PointStyle::Patches)
            .then(|| {
                crate::scene_renderer::marched_codes(
                    view.patch_height_codes_y_x()?,
                    view.patch_surface_status(),
                    patch_frame.w,
                    view.patch_bitmap()?,
                )
            })
            .flatten()
            .and_then(|codes| {
                let r = view.patch_bitmap()?.shape()[0];
                sfmtool_core::reconstruction::PatchSurfaceHeights::from_codes(&codes, r)
            });
        let into_recon = node.transform().inverse().ok()?;
        crate::annotations::distance::texel_under_ray(
            &patch_frame,
            surface.as_ref(),
            into_recon.apply_to_point(&origin),
            into_recon.rotation.to_rotation_matrix() * direction,
            scale,
        )
    }

    /// The four reframes, on the node whose patch the menu opened on.
    ///
    /// Greyed with `refusal` rather than hidden when they cannot run, as every
    /// other entry that makes a version is: a busy node, or a track at infinity,
    /// whose patch is a bearing with no place.
    fn show_patch_entries(
        &mut self,
        response: &egui::Response,
        open: bool,
        node: ReconId,
        refusal: Option<&str>,
    ) -> bool {
        use crate::display_transform::PatchReframe;
        let mut rects = Vec::with_capacity(PatchReframe::ALL.len());
        let shown = crate::context_menu::once_decided(response, open, self.menu_at).show(|ui| {
            for mode in PatchReframe::ALL {
                let button = egui::Button::new(mode.label());
                let entry = match refusal {
                    None => ui.add(button).on_hover_text(mode.hint()),
                    Some(why) => ui.add_enabled(false, button).on_disabled_hover_text(why),
                };
                rects.push((mode.label(), entry.rect));
                if entry.clicked() {
                    self.patch_menu = Some((node, mode));
                    ui.close();
                }
            }
        });
        self.menu_entry_rects = rects;
        shown.is_some()
    }

    /// The point's entries, laid out by [`crate::point_menu::show`], the
    /// function a Track Table row's menu calls too, so the two places offer
    /// one menu (G8). Returns whether the menu is shown on this frame.
    fn show_point_entries(
        &mut self,
        response: &egui::Response,
        open: bool,
        spot: crate::annotations::distance::PointSpot,
        busy: Option<&str>,
        scene: &[SceneNode],
    ) -> bool {
        let inputs = crate::point_menu::PointMenuInputs {
            at_pixel: true,
            busy,
            endpoint_target: self.endpoint_target.as_ref(),
            measurement_start: &self.measurement_start,
        };
        let mut rects = Vec::with_capacity(6);
        let shown = crate::context_menu::once_decided(response, open, self.menu_at).show(|ui| {
            crate::point_menu::show(ui, spot, scene, &inputs, &mut |text, rect| {
                rects.push((text, rect));
            })
        });
        if let Some(gesture) = shown.as_ref().and_then(|shown| shown.inner) {
            self.point_menu = Some(gesture);
        }
        self.menu_entry_rects = rects;
        shown.is_some()
    }

    /// Shows the 3D viewer UI and renders the reconstruction.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn show(
        &mut self,
        ui: &mut egui::Ui,
        // The selected node: its reconstruction is what the viewport's own
        // bindings work within, and its transform is what puts that
        // reconstruction where it is drawn.
        node: &SceneNode,
        // Every loaded node, for the overlays that describe the whole scene:
        // the stats line and the hover text's reconstruction label.
        scene: &[SceneNode],
        // The soloed node, if any — the stats line counts what is drawn, and
        // a solo is half of what decides that.
        solo: Option<ReconId>,
        // What the Track Table asks of the 3D view, which the stats line counts.
        filter_3d: Option<&crate::filter_3d::Filter3d>,
        // The image selection, which `Z` looks through and the overlays draw.
        // Read-only: nothing the viewport draws moves it, and the keys that do
        // move it go through `AppState::select_image` at the app level.
        selected_image: Option<ImageRef>,
        show_grid: bool,
        length_scale: f32,
        status_message: Option<&str>,
        gesture_events: &[GestureEvent],
        scroll_input: &crate::platform::ScrollInput,
        show_controls_help: bool,
        show_fps: bool,
        // The HUD's **Target indicator**: draw the orbit target all the time,
        // not only while Alt is held.
        show_target_indicator: bool,
        scene_texture_id: Option<egui::TextureId>,
        hover_depth: Option<f32>,
        hover_pick: Option<crate::scene_renderer::PickTarget>,
        // Why an edit of the selected node is refused right now, or `None`:
        // what the point menu greys its entries with. Read before the node is
        // borrowed out of the scene, because the answer is the whole state's.
        busy: Option<&str>,
        // The node's bench, as much of it as this layer draws: the focused
        // item, the value its marks unproject through and the node's
        // transform. Read out by the dock for the reason `busy` above is --
        // the state is borrowed mutably further down this same call.
        bench: Option<bench_track::BenchTrack<'_>>,
        // The viewport's own keyboard bindings — `Z` and `Home` — are
        // discrete commands, so they record what they did. Taken as a separate
        // `&mut` rather than through `AppState` because `node` and `scene`
        // above are borrowed out of the same state for the whole call.
        log: &mut ActionLog,
    ) {
        let reconstruction = node.recon();
        // Allocate the entire available space for the 3D view.
        let (response, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let rect = response.rect;
        self.alt_held = ui.input(|i| i.modifiers.alt);

        let current_time = ui.input(|i| i.time);

        // Keyboard arbitration: a HUD `DragValue` in text-entry mode owns the
        // keyboard, and WASD typed into it must not also fly the camera. egui
        // only reports focus for widgets that actually consume text (text edits
        // and `DragValue`s being typed into), so clicking a HUD checkbox does
        // not disarm the fly keys.
        let keyboard_free = !ui.ctx().egui_wants_keyboard_input();

        // Check fly key state early — used by drag handling and supernova suppression.
        // With Ctrl/Cmd down the letter belongs to a shortcut (Ctrl+S saves,
        // Ctrl+D duplicates), and the `key_down` egui still reports for it must
        // not also move the camera. Shift stays free: it is the fly sprint.
        self.fly_keys_held = keyboard_free
            && ui.input(|i| !(i.modifiers.command || i.modifiers.ctrl))
            && ui.input(|i| {
                i.key_down(egui::Key::W)
                    || i.key_down(egui::Key::A)
                    || i.key_down(egui::Key::S)
                    || i.key_down(egui::Key::D)
                    || i.key_down(egui::Key::R)
                    || i.key_down(egui::Key::F)
                    || i.key_down(egui::Key::Q)
                    || i.key_down(egui::Key::E)
            });
        let fly_keys_held = self.fly_keys_held;

        // Animate supernova activation (200ms fade)
        let dt = ui.input(|i| i.stable_dt);
        self.supernova_time = current_time as f32;
        let fade_speed = 5.0; // 1.0 / 0.2 seconds
        if self.alt_held || show_target_indicator {
            self.supernova_active = (self.supernova_active + dt * fade_speed).min(1.0);
        } else {
            self.supernova_active = (self.supernova_active - dt * fade_speed).max(0.0);
        }
        if self.supernova_active > 0.0 && self.supernova_active < 1.0 {
            ui.ctx().request_repaint(); // keep animating the fade
        }

        // Animate camera transition (smooth movement for orbit target, zoom, camera view)
        self.animate_transition(ui, current_time);

        // Initialize view to frame all points on first show
        if !self.view_initialized && !reconstruction.point_set.points.is_empty() {
            let aspect = rect.width() as f64 / rect.height() as f64;
            let points = crate::scene::FitPoints::of(node);
            if let Some(end) = self.camera.compute_fit(&points, aspect, self.maintain_z_up) {
                self.camera.apply_fit(&end);
            }
            self.view_initialized = true;
        }

        // --- The eraser brush and the bench figure's handles, before the
        // viewport's own input ---
        //
        // A stroke of the brush deletes points and a drag that began on a
        // handle is an edit of the track, and neither may also orbit, pan or
        // zoom: the pointer can only mean one thing, and what it means was
        // decided where the button went down. The handles do not respond while
        // the brush is on, so a press on one starts a stroke.
        let brush_owns_pointer = self.begin_brush_frame(ui, &response, node.id);
        let handles = bench
            .as_ref()
            .filter(|_| self.tool == brush::Tool::Navigate);
        let owns_pointer =
            self.update_bench_drag(ui, &response, rect, handles) || brush_owns_pointer;
        // The measurements' marks, lines and off-screen indicator own a press
        // that lands on them (G7), after the bench figure and the brush,
        // which take the press first although the marks are drawn over the
        // figure.
        let owns_pointer = self.update_measurement_press(
            ui,
            &response,
            &painter,
            rect,
            owns_pointer || self.tool != brush::Tool::Navigate,
            current_time,
        ) || owns_pointer;

        // Handle all input.
        //
        // Drag and click need no explicit HUD guard: the HUD is an `egui::Area`
        // on a layer above this panel, and egui's hit test keeps only the
        // top-most layer under the pointer, so `response.dragged()`,
        // `clicked()` and `hovered()` are all false while the pointer is over
        // it. Verified against egui 0.34 in `hud/tests.rs`.
        self.handle_drag(ui, &response, rect, fly_keys_held, owns_pointer);

        // Scroll, pinch and platform gestures cannot rely on that. They gate on
        // `platform::pointer_in_rect`, a raw geometric containment test that on
        // Windows reads the OS cursor position and knows nothing about egui
        // layers, so the HUD and the tool strip have to be excluded by
        // geometry.
        let over_hud = [self.hud_rect, self.tool_strip_rect]
            .into_iter()
            .flatten()
            .any(|over| crate::platform::pointer_in_rect(ui.ctx(), over));
        let pointer_over = !over_hud && crate::platform::pointer_in_rect(ui.ctx(), rect);
        if pointer_over {
            self.handle_scroll(rect, scroll_input, fly_keys_held);
        }
        self.handle_pinch(ui, pointer_over);

        let gesture_events = if pointer_over { gesture_events } else { &[] };
        self.handle_gestures(ui, gesture_events, rect, fly_keys_held);
        self.handle_fly_keys(ui, fly_keys_held, log);
        if keyboard_free {
            self.handle_keyboard(ui, rect, node, selected_image, log);
        }
        // The figure is on top, so a click one of its marks catches does not
        // also reach the points under it: two selections from one click would
        // be two answers to one gesture. A click of the brush is a stroke of
        // one circle, and selects nothing either.
        if !owns_pointer {
            self.handle_click(ui, &response, rect);
        }
        self.show_viewport_menu(ui, &response, rect, busy, bench.as_ref(), scene);

        // After this frame's input, so the step starts from the view the input
        // left and the frame draws the result.
        if self.right_toward_z_up(dt as f64) {
            ui.ctx().request_repaint();
        }

        // Record mouse position in texture pixels for GPU depth readback
        let ppp = ui.ctx().pixels_per_point();
        self.hover_pixel = response
            .hover_pos()
            .map(|pos| texture_pixel(pos, rect, ppp));

        // The brush's region request, after this frame's input has moved the
        // view, so that what it asks for is the picture the next frame draws.
        self.end_brush_frame(ui, &response, node);

        // Compute target view-space position for supernova effect
        let target = self.camera.target();
        let view_pos = self.camera.world_to_view(&target);
        self.supernova_view_pos = [
            view_pos.x as f32,
            view_pos.y as f32,
            -view_pos.z as f32, // positive = in front of camera
        ];

        // Track panel size in physical pixels for the scene renderer
        let ppp = ui.ctx().pixels_per_point();
        self.panel_size = [(rect.width() * ppp) as u32, (rect.height() * ppp) as u32];

        // Background: GPU-rendered scene texture or solid color fallback
        if let Some(tex_id) = scene_texture_id {
            let uv = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));
            let mut mesh = egui::Mesh::with_texture(tex_id);
            mesh.add_rect_with_uv(rect, uv, Color32::WHITE);
            painter.add(egui::Shape::mesh(mesh));
        } else {
            painter.rect_filled(rect, 0.0, Color32::from_rgb(30, 30, 35));
        }

        // Draw grid if enabled
        if show_grid {
            self.draw_grid(&painter, rect, length_scale);
        }

        // Draw axis indicator in corner
        self.draw_axis_indicator(&painter, rect);

        // Update target indicator state for GPU rendering
        self.update_target_indicator_state(ui, show_target_indicator);

        // The measurements: the layer the scene pass drew them into, painted
        // over the scene, the grid and the axes as egui painted them before,
        // then the indicator and the hover text. The instances for the next
        // frame's upload are built only when what they are drawn from has
        // changed; the pull toward the eye, which follows the field of view
        // and the panel's height, is taken after this frame's input has moved
        // the camera.
        if let Some(tex_id) = self.measurement_texture {
            let uv = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));
            let mut mesh = egui::Mesh::with_texture(tex_id);
            mesh.add_rect_with_uv(rect, uv, Color32::WHITE);
            painter.add(egui::Shape::mesh(mesh));
        }
        self.build_measurement_instances();
        self.overlay_view = crate::scene_renderer::OverlayView {
            pixels_per_point: ui.ctx().pixels_per_point(),
            pull_fraction: measurements::toward_eye_fraction(&self.camera, rect) as f32,
        };
        self.draw_measurements(&painter, &response, rect);

        // The focused item, as the scene geometry the next frame's
        // upload draws. Nothing in it depends on the camera, so an upload of
        // the same figure again writes nothing.
        //
        // While a handle is held what is drawn is the **preview**: the track the
        // release would push, through the same function the release goes
        // through, so there is one answer rather than a drawn guess and a
        // pushed result.
        let drag = self.bench_drag;
        self.bench_figure = bench.and_then(|bench| {
            let previewed = drag
                .filter(|drag| drag.node == bench.node)
                .and_then(|drag| drag.edit(bench_track::patch_frame_of(bench.track)?))
                .and_then(|edit| {
                    crate::bench::geometry::apply(bench.track, bench.edited, &edit).ok()
                })
                .map(|(next, _)| next);
            let shown = bench_track::BenchTrack {
                track: previewed.as_ref().unwrap_or(bench.track),
                ..bench
            };
            bench_track::figure(&shown)
        });

        // The lock banner, over the scene and under nothing: it is what the
        // viewport is in the middle of.
        self.draw_lock_banner(&painter, rect, node);
        // The camera model proposal's banner, in the same place: a proposal
        // refuses Move Camera on its node, so the two are never shown together.
        overlay::draw_proposal_banner(&painter, rect, &self.proposal_banner);

        // The brush's circle, over the scene where the pointer is.
        self.draw_brush(ui, &painter, &response);

        // Draw info overlay. The hover label names what is under the pointer,
        // so it is drawn only while the pointer is over the viewport: the
        // read-back that `hover_pick` and `hover_depth` come from runs only
        // then, and what it last read is stale once the pointer is on the HUD,
        // another panel or off the window.
        let fps = 1.0 / ui.input(|i| i.predicted_dt as f64);
        let (hover_depth, hover_pick) = match self.hover_pixel {
            Some(_) => (hover_depth, hover_pick),
            None => (None, None),
        };
        self.draw_info_overlay(
            &painter,
            rect,
            scene,
            solo,
            filter_3d,
            show_controls_help,
            show_fps,
            status_message,
            hover_depth,
            hover_pick,
            fps,
        );
    }

    /// Animates the camera transition (smooth movement for orbit target, zoom, camera view).
    fn animate_transition(&mut self, ui: &egui::Ui, current_time: f64) {
        if let Some(transition) = self.target_transition.as_mut() {
            transition.start_time.get_or_insert(current_time);
        }
        if let Some(ref transition) = self.target_transition {
            if let Some(t) = transition.progress(current_time) {
                self.camera.camera.position = transition.start_position
                    + (transition.end_position - transition.start_position) * t;
                self.camera.camera.orientation = transition
                    .start_orientation
                    .slerp(&transition.end_orientation, t);
                self.camera.camera.target_distance = transition.start_distance
                    + (transition.end_distance - transition.start_distance) * t;
                self.camera.fov =
                    transition.start_fov + (transition.end_fov - transition.start_fov) * t;
                self.camera.world_up = transition
                    .start_world_up
                    .lerp(&transition.end_world_up, t)
                    .normalize();
                ui.ctx().request_repaint(); // keep animating
            }
        }
        // Handle transition completion separately to take ownership
        if self
            .target_transition
            .as_ref()
            .is_some_and(|t| t.progress(current_time).is_none())
        {
            let transition = self.target_transition.take().unwrap();
            let flash = transition.flash_on_complete;
            self.land_transition(transition);
            if flash {
                self.target_flash_start = Some(current_time);
            }
        }
    }

    /// Assign a transition's end state to the camera.
    fn land_transition(&mut self, transition: CameraTransition) {
        self.camera.camera.position = transition.end_position;
        self.camera.camera.orientation = transition.end_orientation;
        self.camera.camera.target_distance = transition.end_distance;
        self.camera.fov = transition.end_fov;
        self.camera.world_up = transition.end_world_up;
        self.camera_view = transition.pending_camera_view;
    }

    /// Where the viewport camera stands now: what [`Self::ease_from`] eases
    /// away from.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn pose(&self) -> ViewPose {
        ViewPose {
            position: self.camera.camera.position,
            orientation: self.camera.camera.orientation,
            distance: self.camera.camera.target_distance,
            fov: self.camera.fov,
            world_up: self.camera.world_up,
            camera_view: self.camera_view.clone(),
        }
    }

    /// Put the camera back at `from` and ease from there to where it stands
    /// now, with the transition the gestures use.
    ///
    /// What the wire's `set_view` does when asked to animate: the form has
    /// already put the camera at its end state, by the same code that answers
    /// it instantly, so the animated and the instant call end in one place.
    /// The ease starts on the next frame the viewer draws.
    ///
    /// A camera view being entered or left is dropped for the length of the
    /// ease and taken up at its end, as [`Self::enter_camera_view`] does. One
    /// that holds on both ends of the ease, looking through the same image, is
    /// kept throughout, so a turn or a change of field of view inside camera
    /// view does not leave it for 200 ms.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn ease_from(&mut self, from: ViewPose) {
        let end = self.pose();
        let same_view = match (&from.camera_view, &end.camera_view) {
            (Some(a), Some(b)) => a.image == b.image,
            _ => false,
        };
        self.camera.camera.position = from.position;
        self.camera.camera.orientation = from.orientation;
        self.camera.camera.target_distance = from.distance;
        self.camera.fov = from.fov;
        self.camera.world_up = from.world_up;
        self.camera_view = if same_view {
            end.camera_view.clone()
        } else {
            None
        };
        self.target_transition = Some(CameraTransition {
            start_position: from.position,
            end_position: end.position,
            start_orientation: from.orientation,
            end_orientation: end.orientation,
            start_distance: from.distance,
            end_distance: end.distance,
            start_fov: from.fov,
            end_fov: end.fov,
            start_world_up: from.world_up,
            end_world_up: end.world_up,
            start_time: None,
            pending_camera_view: end.camera_view,
            flash_on_complete: false,
        });
    }

    /// Land the transition in progress at once, where it would have ended, with
    /// no ease and no flash of the target indicator.
    ///
    /// What the MCP surface's `set_view` does after a gesture's own method has
    /// started one, so the agent's view is the gesture's end state computed by
    /// the gesture's own code, and a screenshot taken straight afterward shows
    /// it. Nothing happens when no transition is running.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn finish_transition(&mut self) {
        if let Some(transition) = self.target_transition.take() {
            self.land_transition(transition);
        }
    }

    /// Applies a depth pick result to set the orbit target with smooth animation.
    ///
    /// Called from `main.rs` after the depth readback completes. Instead of
    /// snapping instantly, starts an animated transition (slerp + lerp with
    /// smoothstep easing over ~200ms).
    pub(crate) fn apply_pick_result(
        &mut self,
        depth: f32,
        click_pixel: [u32; 2],
        current_time: f64,
    ) {
        if depth <= 0.0 {
            return;
        }

        let [px, py] = click_pixel;

        // Convert texture pixels back to screen coordinates for unprojection
        let screen_x = self.pick_rect.left() + px as f32 / self.pick_ppp;
        let screen_y = self.pick_rect.top() + py as f32 / self.pick_ppp;

        let world_point = self
            .camera
            .unproject(screen_x, screen_y, depth as f64, self.pick_rect);

        // Compute the end state: orientation and distance for the new target
        let direction = world_point - self.camera.camera.position;
        let new_distance = direction.norm();
        if new_distance < 1e-10 {
            return; // target too close to camera, would produce NaN
        }
        let new_forward = direction / new_distance;
        let new_distance = new_distance.max(0.1);

        let end_orientation = Camera::orientation_from_forward(new_forward, self.camera.world_up);

        self.start_transition(
            self.camera.camera.position,
            end_orientation,
            new_distance,
            self.camera.fov,
            self.camera.world_up,
            None,
            true,
            current_time,
        );
    }

    /// Move the orbit target onto `point` by the smallest camera motion that
    /// does it, with the same animated transition as [`Self::apply_pick_result`].
    ///
    /// The orientation is kept, so the motion is a pan parallel to the view
    /// plane: the camera moves by the component of the offset to `point` that
    /// is perpendicular to the view direction, and the orbit distance becomes
    /// the remaining component, the point's depth. The point slides to the
    /// centre of the viewport and keeps its apparent size. What a double-click
    /// on a point does after putting it on the bench.
    ///
    /// Returns whether a transition was started. It is not when a camera is in
    /// hand, since every viewport motion then moves the held camera and a
    /// double-click is not a request to move it; nor when `point` is not in
    /// front of the camera, where no pan brings it onto the view axis.
    pub(crate) fn move_target_to(&mut self, point: Point3<f64>, current_time: f64) -> bool {
        if self.camera_lock.is_some() {
            return false;
        }
        self.pan_target_onto(point, self.camera.camera.orientation, current_time)
    }

    /// Move the orbit target onto `point`, turning the camera first when the
    /// point is far from the middle of the viewport, with one animated
    /// transition to the end state.
    ///
    /// A point already inside the middle [`PAN_ONLY_FRACTION`] of the viewport
    /// on both axes is moved to as [`Self::move_target_to`] moves to it. Any
    /// other point, including one behind the camera, first has the camera turn
    /// in place until the point is inside the middle [`TURN_INTO_FRACTION`],
    /// and the pan is then made with that orientation. What a double-click on a
    /// tracked feature in Image Detail, on a track's Bench row in the Scene
    /// tree, or on a row that names a point (a Track Table row, the Scene
    /// tree's `selected:` row) does: the point may be anywhere in the scene,
    /// and a pan alone across a large angle would carry the camera far from
    /// where it was.
    ///
    /// Returns whether a transition was started; not when a camera is in hand,
    /// for the reason [`Self::move_target_to`] gives.
    pub(crate) fn turn_and_move_target_to(
        &mut self,
        point: Point3<f64>,
        current_time: f64,
    ) -> bool {
        if self.camera_lock.is_some() {
            return false;
        }
        let aspect = self.panel_aspect().unwrap_or(16.0 / 9.0);
        let bearing = point - self.camera.camera.position;
        let orientation = self.camera.camera.orientation;
        let in_middle = self
            .viewport_ndc(orientation, bearing, aspect)
            .is_some_and(|ndc| within(ndc, PAN_ONLY_FRACTION));
        let orientation = if in_middle {
            orientation
        } else {
            self.orientation_bringing_into(bearing, aspect, TURN_INTO_FRACTION)
        };
        self.pan_target_onto(point, orientation, current_time)
    }

    /// Turn the camera in place until `direction`, a point at infinity's
    /// bearing in the shared world space, is inside the middle
    /// [`TURN_INTO_FRACTION`] of the viewport on both axes, with the animated
    /// transition the other target moves use.
    ///
    /// What a double-click on a point at infinity does, in the viewport and in
    /// Image Detail alike. A point at infinity is a direction rather than a
    /// place, so there is no target to put on it and no pan that changes where
    /// it is drawn: the camera turns, level with `world_up`, by about as little
    /// as brings the bearing into the middle, and the position and orbit
    /// distance stay. A turn in place is a free look, so camera view is kept,
    /// as nodal pan keeps it.
    ///
    /// Returns whether a transition was started: not when the bearing is
    /// already inside the middle, and not when a camera is in hand, for the
    /// reason [`Self::move_target_to`] gives.
    pub(crate) fn turn_toward_bearing(
        &mut self,
        direction: Vector3<f64>,
        current_time: f64,
    ) -> bool {
        if self.camera_lock.is_some() {
            return false;
        }
        let aspect = self.panel_aspect().unwrap_or(16.0 / 9.0);
        let orientation = self.camera.camera.orientation;
        if self
            .viewport_ndc(orientation, direction, aspect)
            .is_some_and(|ndc| within(ndc, TURN_INTO_FRACTION))
        {
            return false;
        }
        let end_orientation = self.orientation_bringing_into(direction, aspect, TURN_INTO_FRACTION);
        let world_up = self.camera.world_up;
        self.start_transition(
            self.camera.camera.position,
            end_orientation,
            self.camera.camera.target_distance,
            self.camera.fov,
            world_up,
            self.camera_view.clone(),
            false,
            current_time,
        );
        true
    }

    /// Start the transition that ends with `orientation` and with the orbit
    /// target on `point`, reached by a pan from the current position: the
    /// camera moves by the component of its offset to `point` that is
    /// perpendicular to the end view direction, and the orbit distance becomes
    /// the rest. Returns false, starting nothing, when `point` is not in front
    /// of the camera under `orientation`.
    fn pan_target_onto(
        &mut self,
        point: Point3<f64>,
        orientation: UnitQuaternion<f64>,
        current_time: f64,
    ) -> bool {
        let position = self.camera.camera.position;
        let forward = orientation.inverse() * Vector3::new(0.0, 0.0, -1.0);
        let offset = point - position;
        let depth = offset.dot(&forward);
        if depth <= 1e-10 {
            return false;
        }
        let end_position = position + (offset - forward * depth);
        // A pan is a step away from the pose being looked through.
        self.leave_camera_view();
        self.start_transition(
            end_position,
            orientation,
            depth,
            self.camera.fov,
            self.camera.world_up,
            None,
            true,
            current_time,
        );
        true
    }

    /// Where a point on `bearing` from the camera lands in the viewport under
    /// `orientation`, with the viewport's own field of view: [`ndc_of`] for
    /// the lens on screen now.
    fn viewport_ndc(
        &self,
        orientation: UnitQuaternion<f64>,
        bearing: Vector3<f64>,
        aspect: f64,
    ) -> Option<[f64; 2]> {
        let tan_y = (self.camera.vertical_fov(aspect) / 2.0).tan();
        ndc_of(orientation, bearing, tan_y, aspect)
    }

    /// [`orientation_bringing_into`] from the camera's orientation and up as
    /// they are now, through the viewport's own field of view.
    fn orientation_bringing_into(
        &self,
        bearing: Vector3<f64>,
        aspect: f64,
        fraction: f64,
    ) -> UnitQuaternion<f64> {
        let tan_y = (self.camera.vertical_fov(aspect) / 2.0).tan();
        orientation_bringing_into(
            self.camera.camera.orientation,
            self.camera.world_up,
            bearing,
            tan_y,
            aspect,
            fraction,
        )
    }

    /// Starts a smooth animated transition to the given camera end state.
    ///
    /// Captures the current camera state as the start and interpolates over
    /// ~200ms. If a transition is already in progress, it is replaced (the
    /// current interpolated state becomes the new start).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_transition(
        &mut self,
        end_position: Point3<f64>,
        end_orientation: UnitQuaternion<f64>,
        end_distance: f64,
        end_fov: f64,
        end_world_up: Vector3<f64>,
        pending_camera_view: Option<CameraViewMode>,
        flash_on_complete: bool,
        current_time: f64,
    ) {
        self.target_transition = Some(CameraTransition {
            start_position: self.camera.camera.position,
            end_position,
            start_orientation: self.camera.camera.orientation,
            end_orientation,
            start_distance: self.camera.camera.target_distance,
            end_distance,
            start_fov: self.camera.fov,
            end_fov,
            start_world_up: self.camera.world_up,
            end_world_up,
            start_time: Some(current_time),
            pending_camera_view,
            flash_on_complete,
        });
    }

    /// Leave camera view, unless a camera is being moved.
    ///
    /// Every navigation path that would otherwise drop camera view goes through
    /// this, which is the whole of what the lock does to navigation: while a
    /// camera is in hand the viewport *is* the camera, so an input that would
    /// have left it behind moves it instead. See [`crate::camera_lock`].
    pub(crate) fn leave_camera_view(&mut self) {
        if self.camera_lock.is_none() {
            self.camera_view = None;
        }
    }

    /// One frame of **Maintain Z-up**: turn `world_up` a step of `dt` seconds
    /// toward +Z, and roll the view to stay level with it.
    ///
    /// The view direction, the camera position and the orbit target are kept;
    /// only the roll about the view direction changes, as `Home` changes it but
    /// eased over a fraction of a second. The step is chosen from the angle left
    /// and the last frame's speed alone ([`righting::step`]), so any other
    /// motion of the view between two frames is taken as found.
    ///
    /// Nothing turns, and the speed is forgotten, while the setting is off,
    /// while looking through a camera, whose own up is part of what camera view
    /// shows, and while an animated transition runs, since a transition sets
    /// `world_up` itself on every frame. A turn that one of these interrupts
    /// starts again from rest.
    ///
    /// Returns whether the view is still turning, so the caller keeps frames
    /// coming.
    pub(crate) fn right_toward_z_up(&mut self, dt: f64) -> bool {
        if !self.maintain_z_up
            || self.camera_view.is_some()
            || self.camera_lock.is_some()
            || self.target_transition.is_some()
        {
            self.righting_speed = 0.0;
            return false;
        }
        if self.camera.world_up == Vector3::z() {
            self.righting_speed = 0.0;
            return false;
        }
        let forward = self.camera.camera.forward();
        let (up, speed) = righting::step(self.camera.world_up, forward, self.righting_speed, dt);
        self.camera.world_up = up;
        self.righting_speed = speed;
        // Looking straight along the new up there is no roll to level to, and
        // re-deriving the orientation there would pick an arbitrary one, so the
        // orientation is left as it was.
        if forward.cross(&up).norm() > 1e-9 {
            self.camera.set_orientation_from_forward(forward);
        }
        up != Vector3::z()
    }

    /// Cancels any in-progress camera transition, snapping to the current interpolated state.
    pub(crate) fn cancel_transition(&mut self) {
        self.target_transition = None;
    }

    /// The camera view the transition in flight takes up when it lands, held
    /// while it eases: what `camera_lock::follow_camera_view_image` moves to
    /// its photograph's new index, or clears where the photograph is gone, so
    /// the transition lands where the photograph is. `None` when no
    /// transition is running.
    pub(crate) fn pending_camera_view_mut(&mut self) -> Option<&mut Option<CameraViewMode>> {
        self.target_transition
            .as_mut()
            .map(|transition| &mut transition.pending_camera_view)
    }

    /// Where the transition in flight ends: its position, orientation and
    /// orbit distance, and the image it enters camera view through, for the
    /// tests outside this module that check what a gesture started.
    #[cfg(test)]
    pub(crate) fn transition_end(&self) -> Option<TransitionEnd> {
        self.target_transition.as_ref().map(|t| {
            (
                t.end_position,
                t.end_orientation,
                t.end_distance,
                t.pending_camera_view.as_ref().map(|v| v.image),
            )
        })
    }

    /// Frame `points` without turning: keep the orientation and move the
    /// camera so every one of them is inside the middle [`TURN_INTO_FRACTION`]
    /// of the viewport on both axes, the orbit target on their centroid
    /// ([`framing::keeping_orientation`]), with the animated transition the
    /// other target moves use. A single point keeps the orbit distance.
    ///
    /// What a Scene tree double-click on an annotation's row does with the
    /// finite positions of its vertices. Returns whether a transition was
    /// started: not for no points, and not while a camera is in hand, for
    /// the reason [`Self::move_target_to`] gives.
    pub(crate) fn frame_keeping_orientation(
        &mut self,
        points: &[Point3<f64>],
        current_time: f64,
    ) -> bool {
        if self.camera_lock.is_some() {
            return false;
        }
        let aspect = self.panel_aspect().unwrap_or(16.0 / 9.0);
        let tan_y = (self.camera.vertical_fov(aspect) / 2.0).tan();
        let orientation = self.camera.camera.orientation;
        let Some((position, distance)) = framing::keeping_orientation(
            orientation,
            points,
            tan_y,
            aspect,
            TURN_INTO_FRACTION,
            self.camera.camera.target_distance,
        ) else {
            return false;
        };
        // A move is a step away from the pose being looked through.
        self.leave_camera_view();
        self.start_transition(
            position,
            orientation,
            distance,
            self.camera.fov,
            self.camera.world_up,
            None,
            true,
            current_time,
        );
        true
    }

    /// Frame `points`, with the same animated transition the `Z` key uses.
    ///
    /// Shared by `Z` (which frames the selected reconstruction) and the Scene
    /// panel's per-node `Zoom to Fit`, so the two cannot drift apart.
    ///
    /// Points at infinity are framed by direction rather than by position
    /// (`ViewportCamera::compute_fit`), and a panorama's turn is levelled when
    /// Maintain Z-up is on.
    ///
    /// Returns whether a transition was started: not for no points or no
    /// usable aspect ratio, and not while a camera is in hand, for the reason
    /// [`Self::move_target_to`] gives; the caller then says so with
    /// [`FIT_LOCK_REFUSAL`].
    pub(crate) fn zoom_to_fit_points(
        &mut self,
        points: &crate::scene::FitPoints,
        aspect: f64,
        current_time: f64,
    ) -> bool {
        if self.camera_lock.is_some() || points.is_empty() || aspect <= 0.0 || aspect.is_nan() {
            return false;
        }
        let Some(end) = self.camera.compute_fit(points, aspect, self.maintain_z_up) else {
            return false;
        };
        self.start_transition(
            end.position,
            end.orientation,
            end.target_distance,
            self.camera.fov,
            end.world_up,
            None,
            false,
            current_time,
        );
        true
    }

    /// The aspect ratio of the viewport as last laid out, or `None` before the
    /// 3D panel has been shown once.
    pub(crate) fn panel_aspect(&self) -> Option<f64> {
        let [w, h] = self.panel_size;
        (w > 0 && h > 0).then(|| w as f64 / h as f64)
    }

    /// Enter camera view mode with a smooth animated transition.
    ///
    /// Computes the target camera pose from the image's extrinsics **through the
    /// node's transform**, deactivates the current camera view (if any), and
    /// starts an animated transition. Camera view mode is activated when the
    /// transition completes.
    ///
    /// Composing the transform is what makes "look through this camera" show the
    /// transformed scene from the transformed camera: an aligned node's cameras
    /// are drawn where its points are, so the viewpoint has to move with them.
    ///
    /// An image [`look_through_refusal`] refuses changes nothing and writes
    /// the refusal to `log` as a failed row.
    pub(crate) fn enter_camera_view(
        &mut self,
        image_ref: ImageRef,
        node: &SceneNode,
        current_time: f64,
        log: &mut ActionLog,
    ) {
        if let Some(why) = look_through_refusal(node, image_ref) {
            log.fail(Kind::View, why);
            return;
        }
        let end = self.compute_camera_view(image_ref, node);
        record_camera_view(log, image_ref, node);

        // Deactivate current camera view during transition
        self.camera_view = None;

        self.start_transition(
            end.position,
            end.orientation,
            end.distance,
            end.fov,
            end.world_up,
            Some(end.camera_view),
            false,
            current_time,
        );
    }

    /// Enter camera view mode **immediately**, with no animated transition.
    ///
    /// Same end state as [`Self::enter_camera_view`], assigned rather than eased
    /// toward. What the MCP surface's `set_view` uses -- an agent that sets the
    /// view and screenshots straight afterward would otherwise photograph the
    /// middle of the ease -- and what `Move Camera` on a Scene Graph image row
    /// uses, the lock being entered *from* camera view rather than towards it.
    ///
    /// An image [`look_through_refusal`] refuses changes nothing, and the
    /// refusal is returned for the caller to report.
    pub(crate) fn jump_to_camera_view(
        &mut self,
        image_ref: ImageRef,
        node: &SceneNode,
    ) -> Result<(), String> {
        if let Some(why) = look_through_refusal(node, image_ref) {
            return Err(why);
        }
        let end = self.compute_camera_view(image_ref, node);
        self.cancel_transition();
        self.camera.camera.position = end.position;
        self.camera.camera.orientation = end.orientation;
        self.camera.camera.target_distance = end.distance;
        self.camera.world_up = end.world_up;
        self.camera.fov = end.fov;
        self.camera_view = Some(end.camera_view);
        Ok(())
    }

    /// The camera state that looking through `image_ref` lands on.
    ///
    /// Split out of [`Self::enter_camera_view`] so the animated and immediate
    /// entries share one derivation: the two differ only in whether the state
    /// is eased toward or assigned, and a second copy of this arithmetic would
    /// be a second answer to "where does this camera look from".
    fn compute_camera_view(&self, image_ref: ImageRef, node: &SceneNode) -> EnterCameraViewState {
        let reconstruction = node.recon();
        let img_idx = image_ref.index();
        let image = &reconstruction.image_set.images[img_idx];
        // The field of view the photograph was taken with: the image's own
        // focal, adjustment included.
        let camera = reconstruction.image_set.image_intrinsics(img_idx);

        let (world_pose, end_position) = transformed_pose(image, node.transform());
        let r_world_from_cam = world_pose.inverse();

        // The image quaternion is a canonical +Y-up / −Z-forward camera
        // orientation (OpenGL-style), which is exactly the viewport camera
        // convention, so it is used directly with no convention bridge.
        let end_orientation = world_pose;

        let end_distance = reconstruction
            .image_set
            .depth_statistics
            .images
            .get(img_idx)
            .and_then(|stats| stats.observed.median_z)
            // A depth is a length in the node's own coordinates, so a scaled
            // node's median depth has to scale with it.
            .map(|z| z * node.transform().scale)
            .unwrap_or(self.camera.camera.target_distance);

        // world_up = up direction of the end orientation
        let end_world_up = end_orientation.inverse() * Vector3::new(0.0, 1.0, 0.0);

        let end_fov = if !camera.model.needs_ray_path() {
            let (fx, fy) = camera.focal_lengths();
            let vfov_cam = (camera.height as f64 / (2.0 * fy)).atan() * 2.0;
            let hfov_cam = (camera.width as f64 / (2.0 * fx)).atan() * 2.0;
            let aspect = if self.panel_size[0] > 0 && self.panel_size[1] > 0 {
                self.panel_size[0] as f64 / self.panel_size[1] as f64
            } else {
                16.0 / 9.0
            };
            best_fit_fov(vfov_cam, hfov_cam, aspect)
        } else {
            self.camera.fov
        };

        EnterCameraViewState {
            position: end_position,
            orientation: end_orientation,
            distance: end_distance,
            world_up: end_world_up,
            fov: end_fov,
            camera_view: CameraViewMode {
                image: image_ref,
                name: image.name.clone(),
                r_world_from_cam,
                switching_to: None,
            },
        }
    }

    /// Computes the end state for switching camera view, preserving relative orientation.
    ///
    /// Returns `None` if not currently in camera view.
    fn compute_switch_camera_view(
        &self,
        new_image_ref: ImageRef,
        node: &SceneNode,
    ) -> Option<SwitchCameraViewState> {
        let old_r_world_from_cam = self.camera_view.as_ref()?.r_world_from_cam;

        let reconstruction = node.recon();
        let new_img_idx = new_image_ref.index();
        let new_image = &reconstruction.image_set.images[new_img_idx];
        let (new_qwxyz, position) = transformed_pose(new_image, node.transform());

        // Compute new orientation preserving relative viewing direction.
        //   new_orientation = orientation * old_r_world_from_cam * new_qwxyz
        let orientation = self.camera.camera.orientation * old_r_world_from_cam * new_qwxyz;
        let distance = reconstruction
            .image_set
            .depth_statistics
            .images
            .get(new_img_idx)
            .and_then(|stats| stats.observed.median_z)
            .map(|z| z * node.transform().scale)
            .unwrap_or(self.camera.camera.target_distance);

        // Transform world_up through the relative rotation between cameras
        let r_old_cam_from_world = old_r_world_from_cam.inverse();
        let r_world_from_new_cam = new_qwxyz.inverse();
        let up_in_old_cam = r_old_cam_from_world * self.camera.world_up;
        let world_up = (r_world_from_new_cam * up_in_old_cam).normalize();

        Some(SwitchCameraViewState {
            position,
            orientation,
            distance,
            world_up,
            camera_view: CameraViewMode {
                image: new_image_ref,
                name: new_image.name.clone(),
                r_world_from_cam: r_world_from_new_cam,
                switching_to: None,
            },
        })
    }

    /// Step camera view to `new_image` with no animation, preserving the
    /// relative orientation, in the frame its photograph can be drawn.
    ///
    /// Used by the `,`/`.` and `[`/`]` keys and by animation playback for
    /// rapid camera switching. The step is recorded as
    /// [`CameraViewMode::switching_to`] and the camera left where it is: the
    /// app moves it with [`Self::finish_camera_view_switch`] in the frame the
    /// renderer has `new_image`'s photograph to draw, so the pose and the
    /// photograph change together. A step while another waits replaces it,
    /// and a step back to the image shown ends it. **Records nothing**,
    /// unlike the two deliberate entries above: this one follows a selection
    /// step, whose own `Selected image …` entry already says which image —
    /// and a `Looking through …` between every two of those would break the
    /// coalescing that keeps a scrub to one line.
    ///
    /// A turn or an ease that keeps camera view and is still running is
    /// landed first, so the step goes on from where it was going and its end
    /// cannot put back the camera view it started from.
    ///
    /// A step onto an image [`look_through_refusal`] refuses leaves camera
    /// view, keeping the viewport where it is, and returns the refusal for the
    /// caller to report. Staying on the camera stepped from would leave the
    /// sequence position behind the selection, so the next step would come
    /// back to the same refused image.
    pub(crate) fn switch_camera_view(
        &mut self,
        new_image: ImageRef,
        node: &SceneNode,
    ) -> Result<(), String> {
        if self.camera_view.is_none() {
            return Ok(());
        }
        if let Some(why) = look_through_refusal(node, new_image) {
            self.leave_camera_view();
            return Err(format!("{why}. Left camera view."));
        }
        if let Some(transition) = self.target_transition.take() {
            self.land_transition(transition);
        }
        let Some(view) = self.camera_view.as_mut() else {
            return Ok(());
        };
        view.switching_to = (new_image != view.image).then(|| SwitchTarget {
            image: new_image,
            name: node.recon().image_set.images[new_image.index()]
                .name
                .clone(),
        });
        Ok(())
    }

    /// The image a camera-view step goes to while its photograph is read
    /// ([`CameraViewMode::switching_to`]).
    pub(crate) fn switching_to(&self) -> Option<&SwitchTarget> {
        self.camera_view.as_ref()?.switching_to.as_ref()
    }

    /// Whether a camera transition is easing the view.
    pub(crate) fn in_transition(&self) -> bool {
        self.target_transition.is_some()
    }

    /// The camera view the transition in flight takes up when it lands: the
    /// image an eased entry or switch looks through, whose photograph the
    /// frame reads ahead while the ease runs (`app::settle_camera_view`).
    /// `None` when no transition runs, or when the one running ends outside
    /// camera view.
    pub(crate) fn pending_camera_view(&self) -> Option<&CameraViewMode> {
        self.target_transition
            .as_ref()?
            .pending_camera_view
            .as_ref()
    }

    /// Move the camera onto the image a camera-view step goes to, preserving
    /// the relative orientation, as the frame that draws its photograph does.
    ///
    /// `node` is the node the step's image belongs to. The step ends instead,
    /// with the camera left where it is, when that image is not there any
    /// more under its name, or can no longer be looked through: a version
    /// removed it, gave its index to another image, or took its pose.
    pub(crate) fn finish_camera_view_switch(&mut self, node: &SceneNode) {
        let Some(target) = self.switching_to().cloned() else {
            return;
        };
        if let Some(view) = self.camera_view.as_mut() {
            view.switching_to = None;
        }
        if !switch_target_holds(node, &target) {
            return;
        }
        let Some(state) = self.compute_switch_camera_view(target.image, node) else {
            return;
        };
        self.camera.camera.position = state.position;
        self.camera.camera.orientation = state.orientation;
        self.camera.camera.target_distance = state.distance;
        self.camera.world_up = state.world_up;
        self.camera_view = Some(state.camera_view);
    }

    /// End a camera-view step that waits for its photograph, leaving the
    /// camera on the image it shows.
    pub(crate) fn cancel_camera_view_switch(&mut self) {
        if let Some(view) = self.camera_view.as_mut() {
            view.switching_to = None;
        }
    }

    /// Switch from one camera view to another with a smooth animated transition.
    ///
    /// Used by double-click on frustum/image strip when already in camera view.
    /// An image [`look_through_refusal`] refuses changes nothing, camera view
    /// included, and writes the refusal to `log` as a failed row.
    pub(crate) fn animated_switch_camera_view(
        &mut self,
        new_image: ImageRef,
        node: &SceneNode,
        current_time: f64,
        log: &mut ActionLog,
    ) {
        if let Some(why) = look_through_refusal(node, new_image) {
            log.fail(Kind::View, why);
            return;
        }
        let Some(state) = self.compute_switch_camera_view(new_image, node) else {
            self.enter_camera_view(new_image, node, current_time, log);
            return;
        };
        record_camera_view(log, new_image, node);
        self.camera_view = None;
        self.start_transition(
            state.position,
            state.orientation,
            state.distance,
            self.camera.fov,
            state.world_up,
            Some(state.camera_view),
            false,
            current_time,
        );
    }

    /// Look through `image_ref` and turn the view until the feature at `pixel`
    /// in that photograph is inside the middle [`TURN_INTO_FRACTION`] of the
    /// viewport, with one animated transition.
    ///
    /// What a double-click on a Track View row does, in either mode. The row
    /// names an observation rather than a whole image, so the view it opens
    /// shows where that observation is: looking straight through the camera
    /// can leave the feature near the edge of a photograph wider than the
    /// viewport, or off it. Other double-clicks on an image (a frustum, a
    /// thumbnail, a Scene tree row) name no feature and keep
    /// [`Self::enter_camera_view`] and [`Self::animated_switch_camera_view`].
    ///
    /// The view the turn starts from is the one those two land on: the
    /// camera's own pose when entering camera view, and the relative
    /// orientation kept when switching between cameras. The turn is level with
    /// that view's up and uses its field of view, and the feature's bearing is
    /// the ray the lens model maps its pixel from
    /// (`CameraIntrinsics::pixel_to_ray`), put through the camera's world pose.
    /// A feature already inside the middle 1/2 turns nothing, and the result is
    /// a camera view looked around in, as a free look leaves one.
    ///
    /// An image [`look_through_refusal`] refuses changes nothing and writes
    /// the refusal to `log` as a failed row.
    pub(crate) fn look_through_toward_feature(
        &mut self,
        image_ref: ImageRef,
        node: &SceneNode,
        pixel: [f32; 2],
        current_time: f64,
        log: &mut ActionLog,
    ) {
        if let Some(why) = look_through_refusal(node, image_ref) {
            log.fail(Kind::View, why);
            return;
        }
        let end = self.feature_view(image_ref, node, pixel);
        record_camera_view(log, image_ref, node);
        self.camera_view = None;
        self.start_transition(
            end.position,
            end.orientation,
            end.distance,
            end.fov,
            end.world_up,
            Some(end.camera_view),
            false,
            current_time,
        );
    }

    /// Look through `image_ref` turned toward the feature at `pixel`
    /// **immediately**, with no animated transition.
    ///
    /// Same end state as [`Self::look_through_toward_feature`], assigned
    /// rather than eased toward, for the reason [`Self::jump_to_camera_view`]
    /// gives: what the MCP surface's `set_view` `bench_observation` form uses.
    /// It records nothing, so the call's own Action Log row is the only one.
    /// An image [`look_through_refusal`] refuses changes nothing, and the
    /// refusal is returned for the caller to report.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) fn jump_through_toward_feature(
        &mut self,
        image_ref: ImageRef,
        node: &SceneNode,
        pixel: [f32; 2],
    ) -> Result<(), String> {
        if let Some(why) = look_through_refusal(node, image_ref) {
            return Err(why);
        }
        let end = self.feature_view(image_ref, node, pixel);
        self.cancel_transition();
        self.camera.camera.position = end.position;
        self.camera.camera.orientation = end.orientation;
        self.camera.camera.target_distance = end.distance;
        self.camera.world_up = end.world_up;
        self.camera.fov = end.fov;
        self.camera_view = Some(end.camera_view);
        Ok(())
    }

    /// The camera state that looking through `image_ref` turned toward the
    /// feature at `pixel` lands on, shared by the animated and the immediate
    /// entry so the two cannot disagree on where the view ends up.
    fn feature_view(
        &self,
        image_ref: ImageRef,
        node: &SceneNode,
        pixel: [f32; 2],
    ) -> EnterCameraViewState {
        let (position, orientation, distance, fov, world_up, camera_view) =
            match self.compute_switch_camera_view(image_ref, node) {
                Some(s) => (
                    s.position,
                    s.orientation,
                    s.distance,
                    self.camera.fov,
                    s.world_up,
                    s.camera_view,
                ),
                None => {
                    let e = self.compute_camera_view(image_ref, node);
                    (
                        e.position,
                        e.orientation,
                        e.distance,
                        e.fov,
                        e.world_up,
                        e.camera_view,
                    )
                }
            };

        let reconstruction = node.recon();
        let image = &reconstruction.image_set.images[image_ref.index()];
        let lens = reconstruction.image_set.image_intrinsics(image_ref.index());
        let (world_pose, _) = transformed_pose(image, node.transform());
        let aspect = self.panel_aspect().unwrap_or(16.0 / 9.0);
        let tan_y = (camera::vertical_fov(fov, aspect) / 2.0).tan();
        // A pixel the lens maps no ray to has no bearing to turn toward, and
        // the view keeps the image's own orientation.
        let orientation = match lens.pixel_to_ray(f64::from(pixel[0]), f64::from(pixel[1])) {
            Some(ray) => orientation_bringing_into(
                orientation,
                world_up,
                world_pose.inverse() * Vector3::new(ray[0], ray[1], ray[2]),
                tan_y,
                aspect,
                TURN_INTO_FRACTION,
            ),
            None => orientation,
        };

        EnterCameraViewState {
            position,
            orientation,
            distance,
            world_up,
            fov,
            camera_view,
        }
    }

    /// Updates target indicator state for GPU rendering.
    ///
    /// The indicator is drawn while Alt is held, because Alt+click sets the
    /// target and the indicator shows where it stands before the click; while
    /// `show_target_indicator`, the HUD's **Target indicator**, is on; and for
    /// the flash after the target moves.
    ///
    /// Advances the rotation animation and computes flash animation state.
    /// The actual rendering is done by `SceneRenderer::render_target_indicator`.
    fn update_target_indicator_state(&mut self, ui: &egui::Ui, show_target_indicator: bool) {
        self.target_indicator_visible =
            self.alt_held || show_target_indicator || self.target_flash_start.is_some();

        if !self.target_indicator_visible {
            return;
        }

        // Advance rotation animation
        let dt = ui.input(|i| i.stable_dt) as f64;
        self.target_indicator_rotation += TARGET_ROTATION_SPEED * dt;
        if self.target_indicator_rotation > std::f64::consts::TAU {
            self.target_indicator_rotation -= std::f64::consts::TAU;
        }

        // Flash animation: expand radius and brighten on target change
        let current_time = ui.input(|i| i.time);
        let (radius_scale, alpha_scale) = if let Some(flash_start) = self.target_flash_start {
            let elapsed = current_time - flash_start;
            if elapsed > 0.3 {
                self.target_flash_start = None;
                (1.0_f32, 1.0_f32)
            } else {
                let t = (elapsed / 0.3) as f32;
                let ease_out = 1.0 - (1.0 - t) * (1.0 - t); // quadratic ease-out
                (1.0 + 0.5 * (1.0 - ease_out), 1.0 + 1.0 * (1.0 - ease_out))
            }
        } else {
            (1.0, 1.0)
        };

        self.target_indicator_radius_scale = radius_scale;
        self.target_indicator_alpha_scale = alpha_scale;

        // Request continuous repaint for rotation animation
        ui.ctx().request_repaint();
    }
}
