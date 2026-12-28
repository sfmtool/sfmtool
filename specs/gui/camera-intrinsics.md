# Camera Intrinsics: Scene-Graph Node, Image Overlay, Detail Panel

The SfM Explorer shows where a camera *is* and what it *saw*, and this spec
describes how it shows what the camera *is*: which intrinsic model, what focal
length, how far the principal point sits from the image centre, how much the
lens bends, how many degrees off-axis a given pixel looks. `sfm inspect` prints
the same information as a table; the viewer shows it beside the image it
describes.

It does so in three coupled pieces:

1. a **Camera Intrinsics** group in the Scene Graph, beside the
   **Camera Images** group, with a two-way selection coupling between them;
2. an **Intrinsics** overlay layer in the Image Detail panel — independently
   toggled, composing with whichever feature or heatmap mode is active — drawing the
   principal point, angular axes, and the lens's distortion field *on the
   photograph*;
3. a **Camera Intrinsics** dock panel: the parameter table, the distortion
   curve, and — when an image is selected — that image's extrinsics.

Related specs: [scene-graph.md](scene-graph.md) (the tree and the
selection model), [multi-panel-image-browser.md](multi-panel-image-browser.md)
(the Image Detail panel and its overlay modes),
[camera-views.md](camera-views.md) (frustum geometry, distorted frustum
rendering, the FOV maths this reuses), and
[specs/core/camera/camera-model-registry.md](../core/camera/camera-model-registry.md) (the one
declaration each camera model has).

---

## Motivation

Three questions it answers:

- **"Why is this reconstruction warped?"** A bad focal-length prior or a
  runaway `k1` is visible in the numbers long before it is visible in the point
  cloud. Without the panel you would have to leave the viewer and run
  `sfm inspect`.
- **"Is this fisheye actually 180°?"** The intrinsics say `f` in pixels per
  radian; what a user wants is *degrees at the image corner*, and the two are
  separated by a model-dependent projection they should not have to do in their
  head.
- **"Which images share this camera?"** In a rig dataset (`kerry_park`: 24
  frames × 2 fisheyes) the answer is structural, but 48 image rows alone do not
  show that they resolve to two intrinsics; the Camera Intrinsics group does.

---

## Terminology

`.sfmr` uses COLMAP's vocabulary, where a **camera** is an intrinsics record and
an **image** is a posed view that references one. The Scene Graph follows it,
and gives each its own group and count:

| Row | Label | Counts |
|-----|-------|--------|
| Group of posed views | `Camera Images (243)` | `recon.images.len()` |
| Group of intrinsics records | `Camera Intrinsics (2)` | `recon.cameras.len()` |
| Reconstruction row | `1.2M pts · 243 imgs · 2 cams` | points / images / cameras |

Three counts make this the longest row in a panel that defaults to 18% of the
window, so it elides rather than truncating or wrapping: when the row cannot fit
all three, the camera count goes first (it is also on the group row one line
down), then the image count, leaving the point count — which has no other home
in the tree — last to go. The elision is on available width, not on a character
budget, so a widened panel restores the counts.

Two other sites use the word "camera" for something other than an intrinsics
record:

- The node context menu's `Align to ▸` submenu offers **`Camera Poses`**
  (`AlignSource::Cameras`), meaning *align using camera poses* (as against
  `Points`). The label names the poses so it stays distinct from both group
  names.
- Camera **view** mode (`Z`), the viewport HUD's camera section, and
  `camera-views.md` throughout are all about the posed view, and say "camera"
  in that sense.

`SceneNode::show_camera_images` drives frustum and image-quad visibility. It is
named for the images it shows: `scene-graph.md` and `camera-views.md` use the
same field name, and `viewport-hud.md` labels the layer `Show Camera Images`.

---

## Data model

### `CameraRef` and the selection field

A ref type in `scene.rs`, alongside `ImageRef` and `PointRef` and shaped
exactly like them — a `ReconId` plus a local index, with `index()` and
`index_in()`:

```rust
/// A camera intrinsics record within a specific reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CameraRef {
    pub recon: ReconId,
    pub camera: u32,
}
```

and one field in `AppState`:

```rust
/// The selected camera intrinsics, or `None`.
///
/// Coupled to `selected_image`: whenever `selected_image` is `Some`, this is
/// `Some` and names that image's camera. See "The selection coupling".
pub selected_camera: Option<CameraRef>,
```

`selected_camera` is **stored, not derived**. It has to be: a user can select
intrinsics with no image selected at all (that is the point of the group), and
deriving it from `selected_image` would make the Camera Intrinsics panel go
blank the moment they clicked anything else. What is derived is the
*constraint* between the two, enforced in one place.

### The selection coupling

Every write to either field goes through two `AppState` methods, so the
invariant cannot be violated by a caller that forgot it:

```rust
/// Select an image, and with it the camera it uses.
pub fn select_image(&mut self, image: Option<ImageRef>);

/// Select a camera. Clears `selected_image` unless the selected image
/// already uses this camera.
pub fn select_camera(&mut self, camera: Option<CameraRef>);
```

**Invariant.** `selected_image == Some(i)` implies
`selected_camera == Some(camera_of(i))`.

The resulting behaviour, stated exhaustively so the tests can be read off it:

| Action | `selected_image` | `selected_camera` |
|--------|------------------|-------------------|
| Select image `i` | `i` | camera of `i` |
| Select image `i`, already selected | `i` | unchanged (same camera) |
| Select camera `c`, no image selected | `None` | `c` |
| Select camera `c`, selected image uses `c` | **kept** | `c` |
| Select camera `c`, selected image uses `c' ≠ c` | **cleared** | `c` |
| Clear image selection (click empty space, Ctrl-click the selected image, `Esc`) | `None` | **kept** |
| Clear camera selection (Ctrl-click the selected camera, `Esc` again) | **cleared** | `None` |
| Select a different reconstruction | filtered to that recon | filtered to that recon |
| Close the owning node | cleared | cleared |

The "clear camera" row is the invariant closing itself: an image implies its
camera, so clearing the camera has to take the image with it, whatever order a
caller happens to use. The `Esc` sequence never reaches it — the first press
clears the image, the second finds none and clears the camera — but the
guarantee is that no caller *can* reach the forbidden state, not that none
currently tries.

Two other rows are choices rather than consequences, and both go the way the
user's request implies:

- **Selecting the camera an image already uses keeps the image.** The user's
  rule is that a *different* intrinsics deselects the image; the same intrinsics
  is not different, and clearing there would make clicking the highlighted
  intrinsics row of the image you are looking at throw that image away.
- **Clearing the image keeps the camera.** Deselecting a photograph is not a
  statement about the lens, and collapsing the Camera Intrinsics panel because
  the user dismissed an image would be a surprise. `Esc` pressed twice clears
  both — the second press, seeing no image, clears the camera.

`AppState::forget_recon` (which `close_node` and the edits go through) and
`select_recon` filter `selected_camera` by `ReconId` exactly as they already filter
the other three.

### `CameraModel::parameter_names`

The parameter table needs the model's parameters **in declaration order**.
`SfmrCamera::parameters` is a `BTreeMap<String, f64>`, so it can only offer
lexicographic order, which is wrong twice over: it separates related terms, and
for the spline models it orders `bspline_c10` before `bspline_c2`. Python reads
the same order through the binding `CameraIntrinsics.parameter_names`, which
`sfm inspect` prints its parameter table in.

The registry macro already has the ordered field list of every fixed-arity
model, so it generates the accessor rather than anyone writing a second copy —
this is the same "one declaration per camera model" rule
[camera-model-registry.md](../core/camera/camera-model-registry.md) sets out:

```rust
impl CameraModel {
    /// This model's parameter names in declaration order — the order
    /// `sfm inspect` prints and the Camera Intrinsics panel tabulates.
    ///
    /// For the two spline models the trailing `bspline_c{i}` names depend on
    /// the coefficient count, so this returns an owned `Vec<Cow<'static, str>>`
    /// rather than a `&'static [&'static str]`.
    pub fn parameter_names(&self) -> Vec<Cow<'static, str>>;
}
```

Values come with them: `CameraIntrinsics::parameters()` returns
`(name, value)` in that same order, pairing `parameter_names()` with what
`SfmrCamera::from` writes, so a table can never show a parameter the file does
not carry or lose one it does. That is what the tree's hover tooltip and the
panel's table are both built from.

The GUI and `sfm inspect` should agree glyph for glyph, so that a user can diff
the panel against the CLI. Pointing the Python table at this accessor through
the PyO3 bindings is the obvious follow-up and is **out of scope here** — noted
so it does not get quietly forgotten.

### `camera::report` — the derived quantities

Everything the panel and overlay compute beyond raw parameters is pure maths on
a `CameraIntrinsics`, and belongs in `sfmtool-core` where it can be unit-tested
without an egui context. That is
[`camera/report.rs`](../../crates/sfmtool-core/src/camera/report.rs), the
`camera::report` module:

```rust
/// Angles, in degrees, subtended by an image's edges and corners.
pub struct FieldOfView {
    pub horizontal: f64,          // left edge to right edge, through the centre
    pub vertical: f64,            // top edge to bottom edge
    pub diagonal: f64,            // corner to opposite corner
    pub max_off_axis: f64,        // largest θ in the image
}

/// One sample of the model's radial map along a given azimuth.
pub struct RadialSample {
    pub theta_deg: f64,
    pub radius_px: f64,           // |project(ray(θ, φ)) − principal point|
    pub reference_px: f64,        // the same under the model's ideal map
}

/// The displacement of one pixel from where the ideal map would place it.
pub struct DistortionSample {
    pub pixel: [f64; 2],          // where the model actually projects the ray
    pub reference: [f64; 2],      // where the ideal map projects it
    pub theta_deg: f64,           // incidence angle of the sampled ray
}

pub fn field_of_view(cam: &CameraIntrinsics) -> Option<FieldOfView>;
pub fn radial_profile(cam: &CameraIntrinsics, azimuth_deg: f64, samples: usize)
    -> Vec<RadialSample>;
pub fn distortion_field(cam: &CameraIntrinsics, cols: usize, rows: usize)
    -> Vec<DistortionSample>;

/// A sampled field with the summary a consumer quotes off it: the grid, the
/// maximum over the nodes inside `trustworthy_max_theta_deg`, that bound, and
/// how many nodes it left out.
pub struct DistortionExtent {
    pub grid: (usize, usize),     // (cols, rows), rows chosen for square cells
    pub field: Vec<DistortionSample>,
    pub max_px: f64,              // largest displacement over the trusted nodes
    pub limit_deg: Option<f64>,   // trustworthy_max_theta_deg(cam)
    pub excluded: usize,          // nodes outside that bound
}
impl DistortionExtent {
    /// The predicate `max_px` and `excluded` were computed with.
    pub fn trusted(&self, sample: &DistortionSample) -> bool;
    /// Nodes the grid produced, trusted and excluded together.
    pub fn total(&self) -> usize;
}

/// Sample the field at `cols` nodes across and summarize it — the one
/// definition of "how far does this lens move a pixel, and over what part of
/// the frame was that measured". Rows follow the image aspect; a model that is
/// its own ideal map is skipped rather than sampled to a field of zeros.
pub fn distortion_extent(cam: &CameraIntrinsics, cols: usize) -> DistortionExtent;
/// The same displacement at **one** pixel rather than at a grid node —
/// what the overlay's hover readout wants. `distortion_field` is defined in
/// terms of it, so the two cannot disagree about the ideal map.
pub fn displacement_at(cam: &CameraIntrinsics, u: f64, v: f64)
    -> Option<DistortionSample>;
/// 35 mm-equivalent focal length: `f_px · 43.267 / diagonal_px`. `None` for
/// models whose focal length is pixels-per-radian rather than pixels.
pub fn equiv_focal_length_35mm(cam: &CameraIntrinsics) -> Option<f64>;
/// The incidence angle of the ray through a pixel — the frame convention,
/// spelled once, for the overlay's hover readout and the plot's edge markers.
/// A pixel past an `SFMTOOL_FISHEYE` spline's reach, which has no ray, is
/// read on the rim of the reach (`pixel_to_ray_within_reach`): 180°.
pub fn off_axis_angle_deg(cam: &CameraIntrinsics, u: f64, v: f64) -> f64;
/// The largest incidence angle at which the model still describes a lens,
/// or `None` when it does so at every angle. See "The trustworthy domain".
pub fn trustworthy_max_theta_deg(cam: &CameraIntrinsics) -> Option<f64>;
```

### The trustworthy domain

Every function above is defined over the whole image **rectangle**, and that
costs something real: on `kerry_park`'s `OPENCV_FISHEYE` — a circular fisheye in
a square 480 × 480 frame — the displacement field's maximum over a 16 × 16 grid
is **272.7 px**, twenty times the 13 px the lens actually displaces anything.
The image rectangle's corners sit 150° off-axis,
outside the lens's image circle, where the `k1..k4` polynomial is evaluated
with nothing constraining it and has folded: its forward map takes θ = 132.7°
to a radius of 8.8 px, where the equidistant ideal puts it at 299 px. The
number was a true statement about two forward maps and a false one about a
camera.

`trustworthy_max_theta_deg` is how a consumer finds out where that starts, and
`DistortionSample::theta_deg` is what lets it filter — a sample's source pixel
is recoverable from its index, but the angle it looks at is not recoverable
from anything.

This is a property of the **parameterization**, not of fisheyes:

| Models | Bound |
|--------|-------|
| `OPENCV_FISHEYE`, `RADIAL_FISHEYE`, `THIN_PRISM_FISHEYE`, `RAD_TAN_THIN_PRISM_FISHEYE` | the first θ at which the *distorted* radius reaches `FISHEYE_BLEND_START_RAD`, or the radius's own peak if it turns over first |
| `SIMPLE_RADIAL_FISHEYE` | the radius's peak, `θ = 1/√(−3·k1)`, when `k1 < 0` puts it before 180°; otherwise `None` |
| everything else | `None` — trustworthy at every angle |

The four bounded models are exactly the three call sites of `blend_fisheye_ray`
in `camera/distortion.rs` (`OPENCV_FISHEYE` and `RADIAL_FISHEYE` share one).
That function exists precisely because "high-order distortion polynomials
become unreliable approaching their peak": past `FISHEYE_BLEND_START_RAD` of
distorted radius, the model's own inverse stops inverting the polynomial and
slews toward the identity ray, so above that radius the forward and inverse
maps are no longer each other's inverse and neither describes the lens.

`SIMPLE_RADIAL_FISHEYE` is **already** excluded from the blend, deliberately
and with the reasoning written on `simple_radial_fisheye_to_ray`: with one
coefficient `θ_d = θ·(1 + k1·θ²)` there is no high-order polynomial to
distrust. It still folds when `k1 < 0`, past its peak at `θ = 1/√(−3·k1)`,
where its inverse has nothing to return, so its bound is that fold alone.

The unbounded classifications are each their own argument, not a default:

- The two spline models continue `δ` along its end tangent past
  `bspline_*_max`, so their radial map continues linearly there, and they
  enforce `1 + δ'(θ) > 0` as a construction invariant on that tail as well as
  on the domain. There is no peak to approach at any angle.
- The exact maps — the plain pinholes, `SIMPLE_FISHEYE`, `FISHEYE`,
  `EQUIRECTANGULAR` — have no polynomial, and the perspective polynomials are already hard
  bounded at the 90° their projective divide refuses.
- A camera whose `has_distortion()` is `false` is `None` whatever its model: it
  **is** its family's ideal map, the blend interpolates between two identical
  rays, and there is no polynomial to fold. This is the first gate the function
  applies, so a zeroed `OPENCV_FISHEYE` is exact everywhere, as it should be.

The bound is found by walking the camera's own `ray_to_pixel` — a coarse sweep
in θ over eight azimuths brackets the first step at which the distorted radius
either reaches the blend radius or stops increasing, then the bracket is
refined — rather than by reading coefficients, because a second spelling of
four different polynomials is a second thing to keep in step. Eight azimuths
because the thin-prism models are not radially symmetric and the bound is the
*first* azimuth to go.

The function's own `match` is exhaustive with no `_` arm, so a newly registered
model does not build until somebody classifies it; the test corpus asserts the
same classification independently against `MODEL_COUNT`.

**The ideal ("reference") map** is what "distortion" is measured against, and it
is per-family, not per-model:

| Family | Ideal map | Members |
|--------|-----------|---------|
| Perspective | `r = f·tan θ` (pinhole with the same `fx, fy, cx, cy`) | Pinhole, SimplePinhole, SimpleRadial, Radial, OpenCV, FullOpenCV, SfmtoolPinhole |
| Fisheye | `r = f·θ` (equidistant with the same `fx, fy, cx, cy`) | OpenCVFisheye, SimpleRadialFisheye, RadialFisheye, ThinPrismFisheye, RadTanThinPrismFisheye, SimpleFisheye, Fisheye, SfmtoolFisheye |
| Equirectangular | itself | Equirectangular |

Because the reference carries the *same* `fx, fy, cx, cy`, the displacement it
measures is pure lens distortion: neither the focal length, nor a non-square
pixel aspect, nor the principal-point offset leaks into it. A model whose
`has_distortion()` is `false` produces an identically-zero field, and the code
paths that draw it are skipped rather than drawing zero-length arrows.

The fisheye ideal therefore keeps `fx` and `fy` **separate**, even though
`CameraModel::SimpleFisheye` carries only one focal length: four of the
eight fisheye models carry two, and collapsing them would fold the pixel aspect
ratio into a measurement that is supposed to be about the lens alone. It is
implemented as arithmetic rather than as a substitute `CameraIntrinsics` for
exactly that reason.

**Field of view is swept, not subtracted.** Each of `horizontal`, `vertical`
and `diagonal` is the sum of two hops — boundary to image centre, image centre
to opposite boundary — rather than the single angle between the two boundary
rays. The two agree below 180° and only there: the angle between two directions
saturates at 180° and folds back, so a 183° fisheye measured end to end reports
177°, and the two vertical edges of a full equirectangular panorama, being *the
same ray*, report 0°. Both are wrong for exactly the lenses this panel exists to
explain. The sum is exact whenever the three rays are coplanar, which they are
for a perspective or equidistant model with a centred principal point; an
off-centre principal point puts them on a shallow cone and the sum runs slightly
over, which is a far smaller error than the fold it replaces.

`max_off_axis` is the largest angle over the four corners, except for an
equirectangular panorama. The corners of that image are the two poles, 90° off
the axis, and it reaches 180°, straight behind the camera, at the middle of its
left and right edges, so 180° is what it reads.

### Camera-frame conventions, stated once

Both the overlay and the panel do ray maths, and both are one sign flip away
from being confidently wrong, so the conventions are pinned here and cited from
the sections that use them:

- `CameraIntrinsics::pixel_to_ray` / `ray_to_pixel` work in the **canonical
  camera frame: −Z forward, +Y up, +X right**
  (`camera/distortion/projection.rs`). Forward is `(0, 0, −1)`.
- Consequently a ray `(0, sin ε, −cos ε)` with `ε > 0` looks **upward** and
  projects **above** the principal point, and `(sin α, 0, −cos α)` with `α > 0`
  projects to its **right**. Positive elevation is up on screen with no negation
  anywhere — which is why the overlay can label its axes with signed angles and
  have them read correctly.
- Stored poses are world-to-camera in the same canonical convention, as every
  `.sfmr` file stores them. Camera centre is `C = −Rᵀt`;
  the world-space axis triple is `right = Rᵀe₀`, `up = Rᵀe₁`,
  `forward = −Rᵀe₂`.
- `CameraIntrinsics::intrinsic_matrix()` returns `K` in the **optical** frame
  (+Z forward, +Y down), the frame COLMAP's distortion kernels are written in.
  So the projection matrix is `P = K · S · [R | t]` with `S = diag(1, −1, −1)`,
  **not** `K · [R | t]`. The panel that displays `P` displays that product and
  says so.
- Pixel coordinates are the same continuous convention the rest of the viewer
  uses: `(0, 0)` is the top-left *corner* of the image and the centre of the
  top-left pixel is `(0.5, 0.5)`, matching `distorted_mesh.rs`'s `s·w` sampling
  and `validate_keypoints`' `[0, w) × [0, h)` bound. The image centre is
  `(w/2, h/2)`, and it is generally *not* the principal point — showing that
  gap is half the point of the overlay.

---

## Scene Graph: the Camera Intrinsics group

The node body has a group above the images group, so its two rows read:

```
▾ 👁 S 🖱 ▪ kerry_park                      412K pts · 48 imgs · 2 cams
  ▾   Camera Intrinsics (2)
        #0  OPENCV_FISHEYE  480×480   f 129.1/129.3   24 images
        #1  OPENCV_FISHEYE  480×480   f 129.1/129.3   24 images
  ▸ 👁 Camera Images (48)
  ▸ 👁 Points (412,551 · 12 at ∞) [∞]
    👁 Patches
```

**Group row** — `[▸] Camera Intrinsics (2)`

- **No eye.** Every other group row's eye drives a visibility flag on the node;
  intrinsics have no geometry of their own to hide. The column is left blank
  rather than filled with a disabled glyph, and the label indents to match.
- Collapsed by default when the count is > 4, expanded otherwise. A typical
  reconstruction has one camera and a rig has two or three: for those the list
  *is* the answer and hiding it behind a triangle costs a click for nothing.
  Beyond a handful (a per-image-intrinsics solve can produce hundreds) it
  behaves like the images list and stays out of the way.
- Row id `row_id(node.id, "intrinsics")`, per the panel's explicit-id rule.

**Camera row** — `#0  OPENCV_FISHEYE  480×480  f 129.1/129.3  24 images`

- Fields: index, model name, `width×height`, focal length (`f` when
  `fx == fy`, `fx/fy` otherwise, one decimal), and the number of images using
  it. A camera no image references reads `0 images` and is drawn weak — that
  state is legal in a `.sfmr` and worth seeing rather than hiding.
- **Per-image tag.** A camera that varies parameters per image names them
  after the image count, abbreviated in the order the `.sfmr` file lists them:
  `#0  SFMTOOL_PINHOLE β  270×480  f 331.6  17 images  per image: f, pp,
  radial, shutter`, where `f` is the focal, `pp` the principal point, `radial`
  the radial correction and `shutter` the rolling-shutter rates. The tooltip
  names them in full under the parameter list, the rates with the scanlines
  setting they are read on: `Varies per image: focal, principal point, radial
  correction, rolling-shutter rates (read on columns)`. A camera that varies
  nothing per image, a scanlines setting alone included, has neither, so every
  other file's rows are as they were.
- Models flagged beta in the registry (`SFMTOOL_FISHEYE`, `SFMTOOL_PINHOLE`)
  carry a `β` suffix on the model name, and the registry's beta note
  (`CameraModel::beta_note`) is appended to the row's hover tooltip under a
  separator. Not a tooltip on the `β` itself: egui hangs a tooltip off a whole
  widget, and the row is one button, so a sub-span of its label has nowhere to
  put one.
- **Click**: G1 of the interaction rules
  ([interaction-rules.md](interaction-rules.md)),
  `select_camera(Some(CameraRef))` — with the deselect-the-image consequence
  from the coupling table. A Ctrl-click on the selected camera's row is
  `select_camera(None)`, which clears the image with it.
- **Double-click**: G2 for a set of things, the images using this camera,
  and G4. It zooms the 3D viewport to fit every image using
  this camera —
  the same `zoom_to_fit_points` call `zoom_to_node` makes, over that subset of
  the node's **camera centres** rather than over the node's points, leaving
  out an image with no pose, which has no centre. (The two
  frame different things: a node's zoom-to-fit frames its point cloud, and a
  camera has no points of its own.)
  For a rig this frames one sensor's whole trajectory
  in a single gesture, which nothing else in the viewer does.
- **Selected row**: highlighted like a camera-image row. The row is *also*
  highlighted, more weakly, whenever `selected_image`'s camera is this one and
  the row is not itself the click target — but by the invariant those are the
  same row, so in practice one highlight rule covers both and the coupling is
  visible in the tree for free.
- Rows are laid out plainly, not virtualized: the count is bounded by the number
  of distinct intrinsics, which is small even in the pathological case, and the
  list is capped at `LIST_MAX_HEIGHT` — the same cap the images list uses, and
  named for neither list because it is the height of both.
- **Context menu** (G3): one entry, **Switch Camera Model…**, which opens a camera
  model proposal on the row's camera and brings this panel to the front
  ([edits/switch-camera-model.md](edits/switch-camera-model.md) § "Invocation").
  It is greyed, with the reason as hover text, on a busy node, on another camera
  of a node with a proposal open, and on a node with no posed image. The tree
  reports it as `SceneGraphResponse::switch_camera_model`, and the panel keeps
  it for `app.rs` (`SceneGraphPanel::take_switch_camera_model`), which opens
  the proposal once the dock is back in the state, since the raise is a layout
  operation.
- **No hover channel.** Cross-panel hover is a two-field protocol
  (`hovered_image` / `hovered_point`) with an ownership rule per panel
  ([cross-panel-hover.md](cross-panel-hover.md)); a third field would
  have to be threaded through every panel for a payoff — a preview of a
  selection that is one click away — that does not justify it. Hovering a camera
  row shows a tooltip with the full parameter list and nothing else.

**Response plumbing.** `SceneGraphResponse` carries two fields for this,
applied by `dock.rs` in its coarsest-first order (`select_recon`, then
`select_camera`, then `select_image` / `select_point`) so that a camera click
and the recon selection it implies land in the right order:

```rust
pub select_camera: Option<CameraRef>,
pub zoom_to_camera: Option<CameraRef>,
```

---

## Image Detail: the Intrinsics overlay layer

The layer is
[`image_detail/intrinsics/`](../../crates/sfm-explorer/src/image_detail/intrinsics/mod.rs),
split into `controls`, `axes`, `distortion_field` and `hover` under its `mod.rs`.

The intrinsics overlay is an **independent layer**, not an `OverlayMode`
variant. `OverlayMode` stays exactly as it is, with its seven mutually exclusive
feature and heatmap modes, and the intrinsics layer composes with whichever one
is active — including `None`, which gives the clean "just the camera model" view.

This is the right shape because the two answer different questions about the
same photograph and the interesting questions are the *joint* ones: do my
keypoints crowd the distorted rim? Is the reprojection-error heatmap hot
precisely where the distortion field is largest, or is the error uncorrelated
with the lens? Does the principal point sit inside the region the tracked
features actually cover? An exclusive mode makes each of those a matter of
flipping back and forth and remembering, which is exactly what an overlay exists
to avoid.

The layer's state is a sibling struct on `AppState` — not a field of
`FeatureDisplaySettings`, whose name and contents are about *feature* display:

```rust
/// Scene-level state of the intrinsics overlay layer, drawn on the Image
/// Detail panel independently of `FeatureDisplaySettings::overlay_mode`.
pub struct IntrinsicsDisplaySettings {
    /// Draw the layer at all. On by default: the layer is the reference
    /// frame the features sit in, and the first look at a photograph in this
    /// panel is a diagnostic one — where the principal point is, how the lens
    /// bends the rim — whether a human or an agent (via `screenshot`) is
    /// looking. `I` turns it off in one keystroke for the clean view.
    pub enabled: bool,            // default true
    /// Draw the angular axes through the principal point.
    pub axes: bool,               // default true
    /// Draw iso-angle rings at the same angular ladder as the axis ticks.
    pub rings: bool,              // default false
    /// Draw the distortion displacement field. Ignored when the model has
    /// no distortion.
    pub distortion: bool,         // default true
    /// Displacement arrow exaggeration. `None` = auto (see below).
    pub distortion_scale: Option<f32>,
    /// Grid density of the arrow field, arrows across the image width.
    pub grid_cols: usize,         // default 16
    /// Which field the arrows draw: the lens's distortion, or the change to
    /// an open camera model proposal (§ "The Change to proposed field").
    pub field: FieldMode,         // default FieldMode::Distortion
    /// While a proposal is open on the image's camera, draw the axes and
    /// rings through the current camera rather than the proposed one.
    pub axes_on_current_model: bool, // default false
}
```

The principal-point marker is always drawn when `enabled`; `axes`, `rings` and
`distortion` gate the parts of the layer that put real ink on the image.

### Toolbar

The feature filters stay where they are and keep their existing
show-when-`overlay_mode != None` rule — they are unaffected by this layer. The
layer adds one checkbox and, behind it, a settings button:

```
[Overlay: Reproj Error ▾] [Max: 500 ▾] [☐ Min/max size: 0.0 50.0] │ [☑ Intrinsics] [⚙]
```

The toolbar row is already the widest thing in the panel, and adding four more
controls inline would push it onto another row at any reasonable panel width
([multi-panel-image-browser.md](multi-panel-image-browser.md#feature-filtering)
says how the row wraps). So the layer's
sub-toggles live in a popup on the `⚙` button, named `⚙ Intrinsics settings`
in `get_widgets`, which is enabled only while the checkbox is ticked:

```
  ☑ Axes
  ☐ Iso-angle rings
  ☑ Distortion field    ×3 (auto) ▾
    Grid density        16 ▾
  ─────────────────────
  max displacement 12.4 px
```

The scale list follows a checkbox rather than a label, so it has a name of its
own in the accessibility tree and `get_widgets`: the checkbox's text and
`scale`, `Distortion field scale` (`Change field scale` with the change field
shown). `Grid density` and `Field` are named by the labels before them.

When `camera.has_distortion()` is false, the `Distortion field` row is replaced
by a disabled `No distortion` line, so the control never sits there inviting a
click that does nothing.

While a camera model proposal with a fitted camera is open on the image's
camera, the popup also offers `Axes on current model` and a `Field` list,
`Distortion` or `Change to proposed`. With the change field shown, the field
row reads `Change field`, its scale list applies to the change arrows, and the
footer reads `max change 0.69 px` with the count of nodes past the current
camera's trusted bound.

`I` toggles the layer while the pointer is over the Image Detail panel and no
text input or number box has the keyboard, which keeps the letter. It is a
control users flip often, because it composes with the feature modes — that is
the reason it is a layer — and `I` is free there (the panel binds only `Z`).

### Compositing with the feature layers

Two layers drawing on one image need three rules, and all three are forced by
the fact that the feature layer is the *data* and the intrinsics layer is the
*reference frame* it sits in.

**Z-order.** The intrinsics layer draws **beneath** the features, so a keypoint
is never hidden by an axis or an arrow. The one exception is the principal-point
marker, which draws last, on top of everything: it is a dozen pixels of ink
whose whole job is to be locatable, and a dense heatmap would otherwise bury it.

**Colour.** The heatmap modes sweep the full colormap, so no hue is safe to
reserve. The layer therefore draws in near-white with a 1 px dark halo on every
stroke, label and arrow — the standard treatment for annotation over arbitrary
imagery, and legible over both a bright sky and a black colormap floor. Feature
green/red and the selected-feature highlight are untouched, so nothing about the
existing modes has to change.

**Weight.** Axis polylines, rings and arrows draw at reduced opacity (~70%) so
the photograph and the features stay readable through them; the principal point,
the centre marker and all text draw fully opaque. The layer is a reference grid,
not a subject.

### Hover: one tooltip, composed

The feature layer already owns a hover tooltip, hit-testing features through its
kd-tree. Rather than two tooltips fighting for the cursor, there is one, and the
intrinsics readout is appended to whatever the feature layer produced:

- pointer within a feature's hit radius → the existing feature tooltip, with the
  intrinsics readout below a separator;
- pointer anywhere else on the image → the intrinsics readout alone.

Composed, this is better than either alone: hovering a keypoint tells you its
3D point *and* how many degrees off-axis it sits and how far the lens displaced
it — which is the natural way to ask whether a suspicious observation is a
rim-distortion artefact.

The intrinsics readout is suppressed entirely when the layer is off, so the
feature tooltip is byte-for-byte what the panel draws without the layer. Over
a pixel the lens maps no ray to, past the reach of an `SFMTOOL_FISHEYE` spline
([../core/camera/sfmtool-fisheye-kernels.md](../core/camera/sfmtool-fisheye-kernels.md#reach)),
more than `f·π` from the principal point of a `SIMPLE_FISHEYE` camera, or
outside the ellipse with half-axes `fx·π` and `fy·π` around that of a `FISHEYE`
one, the readout is the pixel and `no ray: past the reach of the lens`, with no
ray, angle or displacement.

The tooltip sits right of the pointer with its first line just above it where
that fits, and on another side of the pointer where it does not, inside the
panel and off the pointer (G6 in
[interaction-rules.md](interaction-rules.md)).

### What is drawn

Everything below is computed in image pixel coordinates and mapped through the
panel's existing image-to-panel transform, so it pans and zooms with the
photograph.

**Through the image's own intrinsics.** The layer reads the image's
intrinsics, `ImageSet::image_intrinsics(i)`: its camera's with the image's
intrinsic adjustment applied
([../formats/sfmr-file-format.md](../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional)),
since that is the lens the photograph was taken through. On an
`SFMTOOL_PINHOLE` camera that includes the image's radial correction and its
rolling shutter, read on the camera's scanlines setting
([../core/camera/sfmtool-pinhole-kernels.md](../core/camera/sfmtool-pinhole-kernels.md#per-image-corrections)).
The principal point, its offset from the centre, the axes and rings, the
distortion field and the hover readout are all that image's; the distortion
field and the hover readout's `distortion` line measure the image's whole map
against the family's ideal one, so they include the readout's displacement.
While a camera model proposal is open, the proposed camera is drawn with the
same adjustment applied, as the switch keeps each image's adjustment on top of
whichever camera it becomes. A camera that cannot take the adjustment (a
radial correction or rates on a model other than `SFMTOOL_PINHOLE`) has no
proposed layer, rather than one drawn without the corrections; the switch
refuses a camera whose images carry either correction in any case, so its
proposal has no fitted camera. An image whose adjustment is zero, which is
every image of a file without adjustments, is drawn through its camera exactly.

**The adjustment, in the legend.** When the image's camera varies some
parameter per image (its `per_image_adjustments` is not empty), the legend
leads with one line per varied parameter stating this image's value:
`focal adjustment +1.00%`, the focal scale as a percentage of the camera's
focal, and `principal-point adjustment (+21.6, −10.8) px · (+2.00%, −1.00%) of
the short side`, the offset in pixels and in percent of the image's short side,
the unit it is stored in. On a camera that varies them, two more lines state
the image's lens corrections: `radial correction (+0.01000, +0.02000) · +20.0
px at the spline's domain end`, the correction's two coefficients in units of
the normalized radius and its value at `bspline_rho_max` in pixels of the
image's focal (the second coefficient times the focal), and `rolling shutter
(+20.00, −10.00, +5.00) mrad per short side · rows`, the rates `(ωx, ωy, ωz)`
in milliradians per short side of readout and the camera's scanlines setting,
`rows` or `columns`. A zero adjustment is stated as zero. A camera that
varies nothing per image adds no line, so the legend reads as it always did;
a scanlines setting alone varies nothing and adds none.

**Principal point.** A reticle at `(cx, cy)` — a 3.5 px open ring with four
arms reaching outward from just outside it — drawn last and fully opaque per the
compositing rules above. This is the one mark that must never be lost under a
dense feature overlay.

The middle stays **open**, and the arms start outside the ring rather than
crossing at the centre. Drawn as a cross through the ring, with the halo every
stroke of this layer carries, the two merge into a filled dark disc a few pixels
across with no readable shape in it; leaving the middle open is what makes this
a mark you can put on a pixel. The halo is one and a half pixels wider than its
stroke rather than two for the same reason — at two, the halos of the several
short strokes this reticle is made of merge and the mark is lost inside the
blob.

**Image centre and the offset.** A faint `+` at `(w/2, h/2)` and a thin
connector to the principal point, labelled with the offset in pixels and as a
percentage of the half-diagonal: `Δ (−12.4, +3.1) px · 0.4%`. The whole clause —
the `+`, the connector and the label together — is suppressed when the offset is
under half a pixel: there the two marks land on each other and a second reticle
inside the first one's halo reads as one blob rather than as two coincident
facts. Both checked-in fixtures are in exactly that case. This answers "is the
principal point where it should be?" at a glance, which the number alone does
not.

**Angular axes.** Two polylines through the principal point, sampled by
projecting rays rather than by drawing straight lines:

- horizontal: `ray(α) = (sin α, 0, −cos α)` for `α` on the tick ladder;
- vertical: `ray(ε) = (0, sin ε, −cos ε)`.

Each is drawn as a polyline through densely sampled `ray_to_pixel` results (one
sample per ~4 panel pixels), with tick marks and labels at the ladder values.

**Whether an axis bends is a property of the model, not of how violent its
distortion is.** A purely **radial** model — most of the registry, and both
checked-in fixtures — moves every point along its own radius from the principal
point, so a line *through* the principal point stays exactly straight: on
`kerry_park`'s `OPENCV_FISHEYE` the sampled vertical axis is straight to under a
hundredth of a pixel. What a radial lens does to these axes is bunch the
**ticks** along them — evenly spaced angles landing at unevenly spaced pixels —
and that is the reading the ticks are for. Only the models with decentring terms
(`OPENCV`, `FULL_OPENCV`, and the two thin-prism fisheyes) bend the axes
themselves. Sampling rather than drawing two straight lines is still the right
implementation, because it is what makes that curvature appear with no special
case.

Sampling stops at the first `ray_to_pixel` that returns `None` (outside the
model's domain), that leaves the image by more than 5% of its diagonal, or at
which the **radius from the principal point stops increasing**. An axis is a
scale only where it is monotone: `kerry_park`'s polynomial turns over near 130°
and the radius crashes from 191 px back to 6 px, which without the check draws
the axis back through everything it has already drawn and lands a confident
`−120°` tick between the `−60°` and `−30°` ones.

*Tick ladder*: the **finest** of `1°, 2°, 5°, 10°, 15°, 30°, 45°` that keeps
adjacent ticks at least 48 panel pixels apart at the current zoom — the panel
zooms to 32×, and a ladder fixed at load time would be useless at both ends. The
finest rather than the coarsest, because the coarsest step always clears the
spacing and would put three ticks on a zoomed-in long lens; when even 45° is too
dense to clear it, 45° is what gets drawn. The whole grid is resampled when the
scale crosses a half-octave bucket rather than every frame, per § "Performance
and caching".
Labels are signed (`−20°`, `−10°`, `0°`, `+10°`) with `+` to the right and `+`
upward, per the frame convention above; `0°` is labelled once, on the horizontal
axis, since both axes cross there and the principal-point marker is already
sitting on it. A one-line legend in the panel corner says
`angles: off-axis, + right / + up` so nobody has to infer it.

**Iso-angle rings** (off by default). Closed polylines at each ladder value,
sampled over azimuth, labelled once — on the up-and-left diagonal rather than at
the top, because the top of a `30°` ring is exactly where the vertical axis's
own `+30°` tick lands and the two labels come out stacked saying the same thing
twice. On a fisheye these are the honest picture of the projection and make an
off-centre principal point unmissable; on a long lens they are four
barely-distinguishable circles, which is why they are opt-in.

**Ticks and rings stop at the trustworthy bound; the axes do not.** A tick
claims "this pixel is 60° off axis" and a ring carries the same claim, so
neither is drawn past `trustworthy_max_theta_deg`. The axes themselves continue
past it **dashed** — the same treatment the projection plot gives its curve — so
a reader still sees how much frame lies outside the modelled domain. On
`kerry_park` the frame's mid-edge is past 100° against an 84° bound, so that is
most of the outer third of the picture.

**Distortion field.** `distortion_extent(cam, grid_cols)` — a
`grid_cols × rows` grid over the image, rows chosen to keep cells square, with
the maximum and the excluded count the legend quotes. The layer's arrows are
that extent's samples, split by its own `trusted` predicate so the marked nodes
are exactly the ones the maximum left out. For each grid pixel `u`:

1. `ray = pixel_to_ray(u)` — where this pixel actually looks;
2. `u_ref = reference_project(ray)` — where the family's ideal map would have
   put that same ray;
3. draw an arrow from `u` to `u + s·(u_ref − u)`, `s` the exaggeration.

Arrow direction therefore reads as "the content under *this* pixel belongs
*there*" — the correction itself, drawn on the pixel it corrects.

**The tail is the real pixel**, and that is what settles the direction. The
opposite convention — tail at `u_ref`, head at `u` — is just as true
arithmetically and carries the same sign (a positive `k1` puts `u` outside
`u_ref`, so those arrows point outward, which is faithfully how a pixel moves
from undistorted to distorted). It is nonetheless the wrong thing to draw **on
a photograph**: the field is painted on the distorted image, where every pixel
on screen is an actual pixel, so an arrow tailed at `u_ref` starts at a point
that does not exist in the picture being looked at — and an arrow on a
photograph is read as "this content moves that way", which is only true when the
tail is the real pixel. Tailing at `u` also puts every tail on the exact grid
lattice rather than on the warped one `u_ref` forms, so the field reads as a
field.

Arrowheads scale with magnitude and are omitted below **3** panel pixels: at two
or three pixels two barbs on a short shaft render as a blob rather than as an
arrow, which is what a one-pixel floor put across the middle of `kerry_park`
where the lens displaces almost nothing. Below three quarters of a pixel no
arrow is drawn at all: that is the absence of a measurement, not a small one.

**Only the trustworthy half of the grid is drawn as arrows.** This section's
auto scale fits "the largest displacement in the grid", and on a circular
fisheye that is not a lens at all: `kerry_park`'s frame has corners 150°
off-axis, outside the lens's image circle, where the `k1..k4` polynomial folds
and reports 273 px against the 13 px the lens actually applies. Fitting to that
picks ×1 in a narrow panel and leaves every real arrow invisible, and the
legend's `max N px` would be quoting the artefact. So the field is split by
`DistortionSample::theta_deg` against `trustworthy_max_theta_deg`, and the two
halves differ in kind rather than in degree:

- **inside the bound** — an arrow: scaled to, counted, and the maximum the
  legend quotes;
- **outside it** — a small open dot at the grid node and nothing else. The node
  was sampled and there is no measurement there, which is a different statement
  from "the lens displaces this ray by 240 pixels". Drawn as arrows at the
  trustworthy scale they would also throw a dozen frame-crossing strokes across
  the picture.

The plot solved the same problem for a curve by shading, dotting and excluding
from the range; a field is not a curve — there is no continuous path to dot, and
the region is a ring outside the frame rather than a tail — so what carries over
is the principle: the extrapolated part stays visible, is distinguished in kind,
and is out of every number. Its boundary is the labelled dashed contour the axes
draw.

*Auto scale* picks the smallest `s` from `{1, 2, 3, 5, 10, 20, 50}` that brings
the largest **trustworthy** displacement to at least 8 panel pixels, capped so
that no arrow exceeds one grid cell. The legend states both, always:
`distortion max 12.4 px · shown ×3` — an exaggerated field that does not admit
it is a lie, and this is a diagnostic tool — with a second line
`96 of 244 nodes past 84.5° · marked, not measured` whenever the bound excluded
anything.

The scale is computed **per camera**, not per frame and not per reconstruction.
Per frame would flicker; per reconstruction would scale every camera to the most
distorted one and leave a mild lens with a field too small to read. Per camera
means switching cameras can change the scale under the user, which is accepted:
each camera is exaggerated exactly enough to show *its own* distortion, and the
legend says so every frame. See § "Decisions".

The 8-panel-pixel floor is evaluated at the panel's **fit** scale, not at the
live one. "At least 8 panel pixels" and "computed per camera, not per frame" are
in tension, since panel pixels depend on the zoom: a scale honestly recomputed
against the live view steps down the ladder as the user zooms in, which is the
flicker this section is ruling out. Fixing it at the fit scale resolves it the
way the section asks — the multiplier moves only when the camera or the panel
size does, and zooming in enlarges the arrows along with the photograph. The
one-cell cap is in image pixels on both sides and is view-independent already.

**Spline domain marker.** For `SfmtoolFisheye` / `SfmtoolPinhole`, an extra
dashed iso-contour at `bspline_theta_max` / `atan(bspline_rho_max)`, labelled
`spline domain`. Beyond it the correction continues along its end tangent and
the map continues linearly, so a lens whose image corners fall outside that
contour is being extrapolated — a fact worth seeing on the image, since it
explains residuals
that appear only at the corners.

**Equirectangular.** The axes and rings are drawn from the same ray maths with
no special case (`ray_to_pixel` is defined over the whole sphere and the ticks
come out evenly spaced, which is the correct picture). The distortion field is
suppressed: the model has no distortion parameters by construction. The ladder
extends to ±180° horizontally and ±90° vertically.

**Hover readout.** The text the layer contributes to the panel's tooltip, per
§ "Hover: one tooltip, composed" above:

```
pixel  (1204.5, 733.0)
ray    (0.281, −0.104, −0.954)
off-axis 17.3°   azimuth 159.7°
distortion  4.21 px
```

`distortion` is the same `|u − u_ref|` the arrows draw, at the exact pixel under
the cursor rather than at a grid node — `camera::report::displacement_at`, which
`distortion_field` is itself defined in terms of, so the two cannot disagree
about the ideal map. It carries no sign: it is a magnitude, and a `+` would be
reporting a direction the figure does not have.

The line is omitted entirely for a model with no distortion, and past
`trustworthy_max_theta_deg` it reads `distortion  not modelled past 84.5°` with
**no figure** — beside "off-axis 137.2°" a number there would be read as a
measurement, and it is a fold in a polynomial. Same call as the arrows and the
legend, from the same flag. Inside the bound, a pixel whose ray the model
refuses outright (`displacement_at` returns `None`, as it does past a fold)
reads `distortion  outside the model's domain`, again with no figure. The three
states are implemented in `displacement_line` in
[`image_detail/intrinsics/hover.rs`](../../crates/sfm-explorer/src/image_detail/intrinsics/hover.rs).

Azimuth is measured in the frame `radial_profile` sweeps: `0°` is `+X` (right),
`90°` is `+Y` (up). It is omitted within 0.05° of the optical axis, where "which
way round the axis" has no answer.

This is the cheapest high-value part of the whole overlay: it turns the image
into a calibrated protractor.

The legend in the panel's corner wraps at the panel's width, so a long line in
a narrow panel takes a second line rather than running off it.

### The Change to proposed field

While a camera model proposal
([edits/switch-camera-model.md](edits/switch-camera-model.md)) with a fitted
camera is open on the image's camera, the layer shows what the proposal does to
this photograph. It is
[`image_detail/intrinsics/change_field.rs`](../../crates/sfm-explorer/src/image_detail/intrinsics/change_field.rs).

**The field mode.** `IntrinsicsDisplaySettings::field` is
`FieldMode::Distortion` or `FieldMode::ChangeToProposed`. Opening a proposal
selects `ChangeToProposed` and keeps the mode it replaced in
`AppState::field_before_proposal`; once no proposal is open the kept mode is
put back (`AppState::sync_proposal_field`, called where a proposal opens or is
dropped, after an Apply, and once a frame). A mode chosen in the popup while
the proposal is open stands until it ends. The change mode draws only while a
proposal with a fitted camera is open on the image's camera; on any other
image, and with no proposal, the distortion field is drawn whatever the mode
says. In the change mode the three parts below replace the distortion field.

**Arrows over the image grid.** The grid is the distortion field's, cell
centres at `grid_cols` across with the rows keeping the cells square. For each
node inside the current camera's trusted bound, the arrow's tail is the node,
the pixel the current camera gives a ray, and its head is the pixel the
proposed camera gives that same ray, `proposed.ray_to_pixel(current.pixel_to_ray(u))`.
Past the bound the current camera has no reliable pixel, so the node gets no
arrow. The arrows are drawn as the distortion field's are, exaggerated by the
same auto scale (`distortion_field::auto_scale`, fitted to the largest change)
or the popup's scale, and the legend says both:
`change to proposed max 0.69 px · shown ×20`, with `108 of 256 nodes past 84.1°
· proposed rings every 5°` when the bound excluded any. The `Change field`
checkbox (`IntrinsicsDisplaySettings::distortion`) turns the arrows and the
rings off.

**Past the trusted bound**, the proposed camera's iso-angle rings, in the
proposed camera's colour (a light blue, the accent the Camera Intrinsics panel
draws the proposed camera in), at every multiple of 5° past the fit's largest
angle, out to the frame's corner under the proposed camera and short of its own
trusted bound where it has one. On a Kerry Park fisheye that shows the band
from 85° to the image circle as the proposed camera divides it. A ring's label
is centred above the point it names and moved inward until the whole of it is
inside the panel. It is placed after the grid's labels and the legend, and is
left off where it would touch one of those, the legend's box, or a ring label
already placed (`change_field::label_rect`).

**The observation layer**, drawn in the change mode whether or not the arrows
are: for each observation of the image, a white `+` at the keypoint, a white
line to the observed point's reprojection under the current camera, and a blue
line to its reprojection under the proposed one, both through the image's
stored pose and at true scale. A point at infinity is reprojected as the
direction it is. This is the fixed-set comparison shown where it happens: past
the bound, the current camera's line is the error of the ray it gave the
observation. The keypoints are the ones the proposal read when it opened
([edits/switch-camera-model.md](edits/switch-camera-model.md) § "The proposed
camera"), and the legend adds `140 observations · reprojection: white current,
blue proposed`.

**The axes and rings follow the proposed camera** while the proposal is open
on the image's camera: the axis polylines, ticks, rings, the trusted-bound
contour and the spline domain contour are sampled through the proposed camera.
`Axes on current model` in the popup puts them back on the current camera. The
principal point, the centre offset and the hover readout stay the current
camera's.

### Interaction with the selected point

Unchanged from
[multi-panel-image-browser.md](multi-panel-image-browser.md) §
"Interaction with 3D point selection": the selected 3D point's observation is
highlighted according to the active `OverlayMode`, and the intrinsics layer
neither adds to nor suppresses that. Its contribution is contextual — with the
layer on, the selected observation is visibly *somewhere* in the distortion
field and at some readable off-axis angle, which is the point of composing them.

---

## The Camera Intrinsics panel

The panel is
[`intrinsics_detail/`](../../crates/sfm-explorer/src/intrinsics_detail.rs),
split the way `track_view/body/` is: `intrinsics_detail.rs` owns the state and
the one frame, with `derived`, `header`, `parameters`, `extrinsics`, `format`,
`projection_plot` and `proposal` under it. The histograms and what the plots
share are the crate's `histogram` and `plot` modules, since the Colour Model
panel draws the same histograms, and its cameras' curves on the same axes.

A sixth dock tab, `Tab::IntrinsicsDetail`, title **"Camera Intrinsics"**,
defaulting into the same top-right tab group as Track View, as the non-active
tab. It is a detail view of a selection like its neighbour, and like it is fully
re-dockable.

**Empty state.** `No camera selected` centred, with a line beneath:
`Select a camera under Camera Intrinsics in the Scene panel, or select an
image.` — the second half being the discoverable route, since most users will
reach intrinsics through an image rather than the other way round. With no file
loaded at all the panel says `No reconstruction loaded`, which is what its dock
neighbours say and is a truer answer than pointing at a tree with nothing in
it.

**Populated state**, top to bottom:

### 1. Header

```
kerry_park · Camera #0 · SFMTOOL_FISHEYE · 480×480 · 24 images  [Switch Model…] [Copy ▾]
```

The reconstruction name is included because several nodes can be loaded at once
and `CameraRef` carries a `ReconId`; without it the panel would be ambiguous
exactly when it matters. A beta model appends `(beta)` with the registry's note
as tooltip — and here that really is a tooltip on the `(beta)` itself, unlike
the tree's `β`. The constraint is that egui hangs a tooltip off a
whole *widget*, so a sub-span of one label has nowhere to put one; a tree row is
a single button, but this header is a run of separate labels, so `(beta)` is a
widget in its own right.

`Copy ▾` offers `Parameters (text)`, `Parameters (JSON)`, `K matrix`, and —
when the extrinsics section is showing — `Pose matrix`. `K matrix` is left out
for an `EQUIRECTANGULAR` camera, which has none. A viewer whose numbers
cannot leave it makes users retype them.

`Switch Model…`, beside it, is the panel's one edit: it opens a **camera
model proposal** on the camera, the camera fitted to another model or a spline
camera refitted to another coefficient count or domain end, shown in this panel
before it is applied
([edits/switch-camera-model.md](edits/switch-camera-model.md)). It is greyed,
with the reason as hover text, on a busy node, on a node with a proposal open
on another camera, on a node with no posed image, on an `EQUIRECTANGULAR` camera,
which no lens model describes, and while this camera's
proposal is already open below it. The panel reports the click as
`IntrinsicsDetailResponse::switch_model`, and the dock opens the proposal,
ending a Move Camera lock held on the node first.

The two buttons are laid out first, from the right edge, and the identity line
takes the width they leave, wrapping between its parts (never inside one) onto
a second line when the panel is narrow, so at the default width the size and
the image count sit below the node and camera rather than under `Switch
Model…`. A part that starts a line is not preceded by a `·`. The node label is
the one part that can be wider than that whole width, since it is a file name;
where it is, it is shortened in its middle (`crate::elide::middle`, as the
Background panel does a node's name), with the whole label as its hover text,
and the camera number and model follow on the lines below. At the default 341 px
a node named `seoul_bull_sculpture_ground_truth_v02` reads:

```
seoul_bull_scu…und_truth_v02   [Switch Model…] [Copy ▾]
Camera #0
SFMTOOL_PINHOLE (beta)
270×480 · 17 images
```

### The proposal strip

While a proposal is open on the camera shown, a strip under the header carries
its controls, the fit's one-line report, and **Apply** and **Cancel**
([intrinsics_detail/proposal.rs](../../crates/sfm-explorer/src/intrinsics_detail/proposal.rs);
the controls, the same-model target and the endings are
[edits/switch-camera-model.md](edits/switch-camera-model.md) § "The proposal").
A change of a control is made on the proposal in place and refits it on the
GUI thread. The panel reports Apply and Cancel, and `Escape` while the pointer
is over it, as `IntrinsicsDetailResponse::proposal`, and the dock applies or
drops the proposal. `Escape` cancels only when no popup was open as the frame
began and no field was being edited as the last frame ended: an `Escape` that
closes the Model dropdown, or ends the editing of a field, does only that. The
field is read off the last frame because egui drops the keyboard focus on an
`Escape` as the next frame begins, before the panel draws. Each control is a
row of its own that wraps, so at a narrow panel what follows a control (the
camera's own value, the default and its `Default` button) moves to the next
line and stays on screen. A camera that varies parameters per image gets a
**Drop per image** row of checkboxes, one per parameter, in the words of the
`per image` summary; one the target cannot carry is ticked and greyed, and a
radial correction the switch refits to a moved spline domain end is cleared
and enabled, with a second line under the fit's report saying how far the
images' curves moved
([edits/switch-camera-model.md](edits/switch-camera-model.md) § "Dropping
per-image parameters"). The panel showing another
camera of the node shows no strip.

While the strip is shown and the fit succeeded, the **Parameters** and
**Derived** tables are drawn twice, under `Current` and `Proposed`: the current
camera's and the proposed one's, the per-image statistics in the current one's
alone (§ "2. Parameters"). The proposed one's Parameters heading carries a line
naming the per-image parameters the proposal keeps, whose values the switch
leaves as they are, those it refits to a moved domain end, and those it drops:
`Per image, unchanged from Current: focal and principal point. Dropped per
image: radial correction and rolling-shutter rates.`, or `… Refitted to the
new domain: radial correction.` They are side by side when the panel is wide
enough for both at their natural width, which an invisible sizing pass
measures, and one above the other otherwise, so neither runs into the other.
The sizing pass is clipped to nothing, so its copies of the tables' widgets
take no pointer and `get_widgets` does not list them: each bin and each other
widget of the tables is listed once, as drawn.
The two derived tables both carry the aspect row when either camera has two
focal lengths, reading `single focal` for the one that has one, so their rows
stay in line side by side. The derived table's long values (the principal
point offset and the distortion) wrap at the panel's right edge, so in a narrow
panel they take a second line rather than running past it. A proposal whose fit
was refused has no proposed camera, and the panel shows the current camera's
tables alone, with no `Current` and `Proposed` headings. `K` and the
extrinsics stay the current camera's. The projection plot compares the two
cameras (§ "4. Projection plot", "While a proposal is open"), and the Image
Detail intrinsics layer shows the change on the photograph (§ "The Change to
proposed field").

Under the fit's line the strip shows the **observation comparison**, which the
proposal's job sends when its switch returns
([edits/switch-camera-model.md](edits/switch-camera-model.md) § "The
proposal's job"): the median, 90th percentile and largest reprojection error of
the camera's observations under the current camera and the proposed one, over
one fixed set, and the same for those past the current camera's trusted bound,
with their count (`observations 4210: median 0.298 → 0.301 px, p90 0.610 →
0.620 px, max 3.100 → 2.950 px`, then `past 84.5°: 58: median …`, or `none past
84.5°`). It needs the reconstruction's pixels, which on a `sift_files` node
without the inline keypoint column are read from the `.sift` files on the job's
thread rather than in the frame. Until the job has sent it the strip reads
`Comparing the observations…`, and where the switch refused (a `.sift` file
that cannot be read) its sentence stands in its place in the error colour. Each
line wraps at the panel's edge. A refused fit shows none.

Under the comparison is the **Preview retriangulation** checkbox, off when a
proposal opens, which moves the points and surfels of the proposal's tracks in
the 3D view to where Apply will put them, and back when it is cleared
([edits/switch-camera-model.md](edits/switch-camera-model.md) § "The
preview"); the 3D view's banner gives its counts
([viewport-hud.md](viewport-hud.md) § "The proposal banner"). It is greyed,
with `retriangulate_points`' refusal sentence as hover text, on a node whose
observations carry no pixel, and with `The fit was refused, so there is nothing
to preview.` while the fit is refused. The checkbox takes no keyboard focus, so
it leaves the `Escape` rule above as it is.

### 2. Parameters

The model's parameters in `parameter_names()` order — declaration order, the
same order `sfm inspect` prints. `EQUIRECTANGULAR` has none, and `None: a full
360° × 180° panorama, set by the image size.` stands in place of the table:

| Parameter | Value |
|-----------|-------|
| `focal_length_x` | 129.149994 |
| `focal_length_y` | 129.257363 |
| `principal_point_x` | 240.000000 |
| `principal_point_y` | 240.000000 |
| `radial_distortion_k1` | 0.038113 |
| `radial_distortion_k2` | −0.008009 |
| `radial_distortion_k3` | 0.008330 |
| `radial_distortion_k4` | −0.002690 |

Six decimals, right-aligned, monospaced, matching the CLI. The spline models'
`bspline_c{i}` rows are listed after the named parameters in index order (which
is why `parameter_names()` exists), preceded by their domain end. Two of the
spline rows are not quantities in the units of the rest and print differently,
in the same column width: `bspline_coeff_count` is a count and prints as an
integer (`8`, not `8.000000`), and `bspline_theta_max` is an angle the file
stores in radians and prints in degrees, as every other angle in the panel is
shown (`150.000000°`, not `2.617994`). `bspline_rho_max`, a tangent, prints as
stored. `Parameters (text)` copies the shared parameters as the table reads
them, these two rows included, and not the `per image` rows below; `Parameters
(JSON)` copies the stored values at full precision.

**Per-image statistics.** A camera can vary its focal, its principal point and,
on `SFMTOOL_PINHOLE`, its radial correction and rolling-shutter rates per image
([../formats/sfmr-file-format.md](../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional)).
For each component of each parameter the camera varies, the table carries a
`per image` row beside the shared parameter it adjusts, holding the statistics
of the images' values: the mean, the standard deviation, the smallest and
largest value, and how many images lie more than two standard deviations from
the mean, out of how many. They are computed by
`image_adjustment_statistics`
([image_adjustment_statistics.rs](../../crates/sfmtool-core/src/reconstruction/image_adjustment_statistics.rs))
over the camera's posed images, or all its images where none is posed, the
images `drop_image_adjustments` takes its mean over
([../core/reconstruction/drop-image-adjustments.md](../core/reconstruction/drop-image-adjustments.md)),
so the mean the panel states is the value a drop folds into the camera. For
the seoul_bull ground truth `_v02`, whose camera varies all four:

```
Parameters
Per image, over 17 images: focal, principal point, radial correction,
rolling-shutter rates.
focal_length              331.609029
  per image focal     mean +0.000%  sd 0.484%  min −0.941%  max +0.661%  0 of 17 past 2 sd
principal_point_x         126.802752
  per image Δcx       mean +0.000 px  sd 2.887 px  min −4.646 px  max +5.569 px  0 of 17 past 2 sd
principal_point_y         243.788600
  per image Δcy       mean +0.000 px  sd 3.037 px  min −7.783 px  max +3.781 px  2 of 17 past 2 sd
bspline_rho_max             0.774720
bspline_coeff_count                4
bspline_c0                  0.005107
bspline_c1                  0.013143
bspline_c2                  0.025602
bspline_c3                  0.024083
  per image e0        mean +0.000000  sd 0.002650  min −0.003076  max +0.005934  1 of 17 past 2 sd
  per image e1        mean +0.000000  sd 0.001552  min −0.002522  max +0.004300  1 of 17 past 2 sd
  scanlines           columns
  per image ωx        mean +0.000  sd 1.791  min −3.188  max +4.218  mrad per short side  1 of 17 past 2 sd
  per image ωy        mean +0.000  sd 2.112  min −3.319  max +3.809  mrad per short side  0 of 17 past 2 sd
  per image ωz        mean +0.000  sd 1.201  min −1.913  max +2.062  mrad per short side  0 of 17 past 2 sd
```

- **Where each row sits.** The focal's row follows the last focal length, since
  one scale multiplies both on a two-focal model; `Δcx` follows
  `principal_point_x` and `Δcy` `principal_point_y`; the radial correction's
  two coefficients `e0` and `e1` follow the spline, whose whole curve they
  adjust; and the rates, which no shared parameter is, end the table after a
  `scanlines` row naming the camera's setting (`rows`, `columns` or `not
  known`).
- **Units.** The focal scale is a percentage of the camera's focal; the
  principal-point offsets are in pixels, the stored offset times the short side
  `min(width, height)`; the radial correction's coefficients are the stored
  numbers, in units of the normalized radius; and the rates are in
  milliradians per short side of readout, the stored radians per short side
  times 1000, the unit Image Detail's legend states one image's rates in, named
  in a cell of their own. The percentages, pixels and milliradians are shown to
  three decimals and the radial coefficients to six, each with its sign, and a
  value that rounds to zero reads `+`.
- **The focal is taken in log space**, as the bundle adjustment re-centres it
  and a drop folds it: the mean is the geometric mean of `1 + s` less one,
  `exp(mean ln(1 + s)) − 1`, as a percentage, so right after a solve it reads
  `+0.000%` where an arithmetic mean of `s` would sit above zero by half the
  variance; the standard deviation is that of `ln(1 + s)`, which for small
  values reads as a fraction of the focal as `s` does; the minimum and maximum
  are the smallest and largest `s`; and the count past two deviations is
  counted in `ln(1 + s)`.
- **What does not vary is named, not left out.** A line under the heading names
  what the camera varies per image, then what it does not (`Not varied:
  radial correction, rolling-shutter rates.`), then what its model cannot
  carry (`Not on OPENCV_FISHEYE: radial correction, rolling-shutter rates.`).
  A parameter the camera varies whose values are all zero has a row of zeros,
  `mean +0.000%  sd 0.000%  …  0 of 17 past 2 sd`, so "varies, all zero" and
  "does not vary" read differently. A camera that varies nothing per image has
  no line and no row: its table is as it always was.
- **Layout.** A `per image` row's label is weak, so the shared parameters stand
  out, and its statistics are one label that wraps between its cells and never
  inside one (the spaces within a cell are non-breaking), so at a narrow panel
  a row takes more lines rather than running past the edge. Each row's label
  has a tooltip saying what the numbers are, what images they are over and
  what the histogram's lines mark.
- **With a proposal open** the statistics are stated once, in the `Current`
  table: they are the images' values, which a switch of model does not change,
  and not a statement about either lens.

**Per-image histograms.** Each `per image` row with numbers, all but
`scanlines`, carries a histogram of its images' values, 180 px wide and 40 px
tall, hand-painted with the projection plot's palette, scale and tick ladder
([histogram.rs](../../crates/sfm-explorer/src/histogram.rs),
with what the two share in
[plot.rs](../../crates/sfm-explorer/src/plot.rs)). At 1800 px
the Δcx row reads as below, the histogram beside its numbers, its six bins 2 px
wide from −6 to 6 px:

```
  per image Δcx   mean +0.000 px  sd 2.887 px  …  0 of 17 past 2 sd   ▂▅█▆▃▃
                                                                   −5  0  5
```

- **Where it goes.** Where the table leaves room for it, measured with each
  row's statistics on one line, the histograms go in a third column of the
  table, beside the statistics and level with them, all in one column.
  Otherwise, as at the stock window's 341 px, each goes under its row's
  statistics in the same cell, at most 180 px wide and never wider than the
  cell, and the row's label keeps level with the statistics' first line. Either
  way nothing the table paints overlaps another string or a bin, and nothing
  runs past the panel's edge, at 341, 482 and 1800 px.
- **Units.** The values are in the row's units: the focal scale `s` in percent,
  the principal-point offsets in pixels, the radial coefficients as stored and
  the rates in milliradians per short side.
- **The bins.** A histogram of `n` values aims for `⌈√n⌉` bins, at least 2 and
  at most 20, and rounds the width that gives, the values' spread over that
  count, to the nearest step of the 1/2/5 ladder the axes walk, nearest on a
  log scale, so every edge is a multiple of a round step in the row's unit.
  Nearest rather than up, since rounding a width of 2.1 up to 5 would leave 17
  images in four bins. The bins
  run from the step below the smaller of the smallest value and the lower
  two-standard-deviation bound to the step past the larger of the largest value
  and the upper bound, so both bounds and every value are on the axis; a bin
  holds the values from its lower edge up to, and not including, its upper
  edge. Values that are all equal, one image's among them, make one bin
  centred on the value, as wide as the smallest ladder step of at least a
  fifth of it, or one unit wide for zero. Over 400 images the bins leave out
  the farthest values at each end, which are counted in one end bin
  ([colour-model-panel.md](colour-model-panel.md#the-histograms)). A bar's
  height is its count over the fullest bin's.
- **The marks.** The mean is a solid line and the bounds two standard
  deviations either side of it dashed lines, in the colour of the projection
  plot's ideal map, so the images past the dashed lines are the ones the row
  counts past 2 sd; zero is a grey line wherever it is on the axis, drawn under
  the mean, which right after a solve sits on it. Tick labels on the ladder
  sit under the axis, each left off where it would run past the histogram or
  into the one before it.
- **The focal is binned as `s`**, the number the row's minimum and maximum
  are, in percent, while its mean and bounds are mapped back from the log
  space its statistics are taken in: the mean at the geometric mean, and the
  bounds at `exp(mean ln(1 + s) ± 2 sd) − 1`. Since that map is monotone, an
  image is past a dashed line exactly when the row counts it past 2 sd.
- **The images binned** are the ones the statistics are over, the camera's
  posed images or all of them where none is posed. An unposed image's values
  are left out, as they are of the statistics and of the mean a drop folds, so
  a histogram's counts add up to the `of 17` the row states.
- **Hover.** Hovering a bin outlines it, brightens its bar, draws a translucent
  band behind the bar and shows a tooltip
  naming the component, the bin's range and its count, `Δcy from 2 to 4 px: 3
  of 17 images`, then each of its images with its value in the row's
  spelling, ordered by value, up to twelve and then `… and 5 more`, and last
  the image a click selects, `Click to select IMG_0039.jpg.` (or `… is
  selected.`). The image a click would select is also the panel's hovered
  image, so its frustum and its thumbnail light up as for any other hover
  ([cross-panel-hover.md](cross-panel-hover.md)).
- **Click.** The viewer selects one image at a time
  (§ "The selection coupling"), so a click on a bin selects one of its images:
  the first, by value, when none of them is selected, and otherwise the one
  after the selected one, wrapping round, so repeated clicks step through the
  bin and an outlier alone in its bin is one click from Image Detail. Its
  camera is the camera shown, so the panel keeps showing it, and its pose block
  appears below. The bin holding the selected image is outlined, and the bin
  holding the image hovered in any panel has a brighter bar with the band
  behind it. The outline and the band span the height of the plot rather than
  the bar's, so they show on a bin of one image, whose bar can be a pixel tall,
  and every bar's height stays its count's.
- **On the wire.** Each bin is a button named for what it holds, `per image Δcy
  2 to 4 px: 3 images`, so `get_widgets` lists it and `click` can press it, and
  `get_camera_intrinsics` reports each component's bins
  ([mcp-server.md](mcp-server.md#list_camera_images--get_camera_image--get_camera_intrinsics--get_intrinsic_adjustments--get_point)).

MCP `get_camera_intrinsics` reports the same statistics in their stored units
and `get_intrinsic_adjustments` every image's values
([mcp-server.md](mcp-server.md#list_camera_images--get_camera_image--get_camera_intrinsics--get_intrinsic_adjustments--get_point)).

### 3. Derived

A second table, visually separated, holding what the parameters *mean*:

| Row | Value | Notes |
|-----|-------|-------|
| `fx, fy` | `129.150, 129.257 px/rad` | unit is `px` for perspective models, `px/rad` for equidistant/equirectangular — mislabelling this is the single easiest way to make a fisheye's focal length look absurd. An equirectangular camera shows `width / 2π` and `height / π`, which follow from its image size |
| aspect `fy/fx` | `1.0008` | hidden when the model has one focal length |
| principal point offset | `(+0.000, +0.000) px · 0.00% of half-diagonal` | from the image centre |
| horizontal FOV | `212.9°` | mid-left pixel to mid-right pixel |
| vertical FOV | `212.8°` | |
| diagonal FOV | `301.0°` | corner to opposite corner; no row for an equirectangular camera, whose corners are the poles, so that the diagonal is the vertical span again |
| max off-axis angle | `150.5°` | largest θ in the image, over the four corners or, for an equirectangular camera, 180°; the number that answers "is this really 180°?" |
| 35 mm equivalent | — | absent here: the row is shown for perspective models only (`f_px · 43.267 / diagonal_px`, sensor-independent by construction), and is undefined for a focal length in pixels per radian |
| distortion | `yes — max 13.0 px inside 84.1°` / `yes — max 12.4 px over the image` / `none` | from `has_distortion()` plus the field's maximum, bounded by § "The trustworthy domain" |

The spans past 180° are not a bug in the example: this camera's image rectangle has
corners outside the lens's image circle, where the `k1..k4` polynomial has folded, and
the corner-derived rows say so honestly. § "The trustworthy domain" works through what
each of these readings is about for exactly this camera.

**The distortion row bounds its own domain.** The maximum is
`distortion_extent(cam, 16)`'s — a 16-column grid, with the row count chosen to
keep the cells square, restricted to the nodes inside
`trustworthy_max_theta_deg` — and the row names the bound it used:
`yes — max 13.0 px inside 84.1°`. It is the same call the Image Detail overlay
layer makes for its arrows, at the same default density, so the panel's number
and the overlay's legend describe one field by construction rather than by two
implementations agreeing. Its tooltip
says how many of the grid's nodes were dropped and why. Unqualified the number
would be a true statement about two forward maps and a false one about a
camera: on `kerry_park` the maximum over the whole rectangle is **272.7 px**,
twenty times what the lens displaces anything (§ "The trustworthy domain").
When the bound excludes no node — because the model is trustworthy everywhere,
or because its bound sits beyond every node the grid produced — the row falls
back to the plain `over the image` phrasing, since a qualifier that excludes
nothing is the same statement one clause longer.

The row deliberately does **not** say "at the corner", for two reasons, both
found against the real fixtures. `distortion_field` samples cell *centres*, so
a corner is never one of the nodes; and the maximum is not guaranteed to sit at
a corner anyway — a mustache polynomial or a thin-prism term can put it
elsewhere.

Then `K`, rendered as a 3×3 grid, with the note that it is the optical-frame
matrix and that `P = K · S · [R|t]`. The part about `P` is left out for a fisheye,
which has no such matrix (§ "5. Extrinsics"), and the whole `K` section for an
equirectangular camera, whose longitude and latitude no matrix applies to. Each
column of a matrix grid is as wide as its widest number, so `K` fits the panel at
its stock 341 px; the copied text keeps the fixed column width.

### 4. Projection plot

Two stacked plots sharing an x axis of incidence angle `θ` in degrees, from 0 to
the max off-axis angle plus 5% margin. Hand-painted with `egui::Painter`: the
crate has no plotting dependency, the app already hand-paints its other
diagnostics, and the reference curve, the azimuth band and the annotation
markers are all custom work that a general plotting widget would not shorten.

**Upper plot — the radial map**, `r(θ)` in pixels:

- solid: the model's actual `|project(ray(θ)) − c|`;
- dashed: the family's ideal map (`f·tan θ` or `f·θ`);
- a band between the min and max over 32 azimuths, drawn on **both** plots and
  only when the model is azimuth-dependent (`fx ≠ fy`, or tangential /
  thin-prism terms present). The band is how decentring distortion becomes
  visible at all — a single-azimuth curve hides it completely. The condition is
  *measured*, not looked up: the band is drawn when it is wider than 0.05 px
  somewhere, which is that condition evaluated rather than a second per-model
  table to keep in step with the first.

**Lower plot — the residual**, `Δr(θ) = r − r_ref` in pixels, zero line marked.
This is the one that shows the shape of the distortion, since on the upper plot
a 12-pixel departure from a 700-pixel curve is invisible.

**Markers on both**, as labelled vertical rules: θ at the mid-edges, θ at the
corner, the spline domain end where there is one, and the 90° asymptote for
perspective models. A rule the axis does not reach is not drawn rather than
clamped to the border, where it would read as a fact about the last angle
plotted — which in practice means the 90° asymptote appears only for a lens
wide enough to be getting near it.

**The extrapolated region.** The x axis runs to the frame's own corner angle,
and on a circular fisheye most of that is outside the lens's image circle,
where § "The trustworthy domain" says the model has stopped describing
anything. Drawing that stretch as the same kind of fact as the rest would be
the plot's version of quoting a maximum the lens never applies, so
everything past `trustworthy_max_theta_deg` is drawn as extrapolation and says
so three ways at once:

- the region is washed over, bounded by a coloured rule, and labelled
  `extrapolated past 84.1°`;
- the model's curve continues into it **dotted** rather than solid, so a reader
  following the curve is told again at the moment they cross;
- both y axes are scaled to the **trustworthy samples alone**, so the fold does
  not flatten the part of the plot that means something. The dotted curve then
  dives out through the frame, clipped, which is a fair picture of what the
  polynomial is doing.

A caption under the plots states both numbers together — the bound and how far
the frame reaches past it — because that gap is itself the diagnostic.

The axis is deliberately **not** cut short at the bound. How much of a frame
falls outside the lens's modelled domain is exactly what a reader wants to know
about a circular fisheye, and it is only visible if the axis still reaches the
corner. On `kerry_park` that means roughly half the plot's width is shaded,
which is the honest proportion.

**No distortion.** Both plots still draw — the projection curve is a fact about
the camera whether or not it is distorted, and an empty panel would be a worse
answer than a straight line. The residual plot collapses to its zero line (with
a symmetric range, so the zero line lands in the middle rather than on a
border), and a banner across it reads `No distortion — this model is exactly
{a pinhole | an equidistant fisheye | its own reference map}`, which says the
camera is undistorted in terms that say *what* it is rather than only what it
is not. The third branch is `EQUIRECTANGULAR`, which
is its own reference and is neither of the other two.

**The key is words, not glyphs.** `solid: model · dashed: ideal r = f·θ` rather
than a `──`/`╌╌`/`▨` sample key: the words name what each line is, and they
need no box-drawing or geometric-shape glyph from the viewer's fonts
([architecture.md](architecture.md) § "Fonts"). The key is one label that
wraps, so in a narrow panel it takes a second line rather than running a
wrapped part into the one before it.

**Labels stay apart.** A rule's label goes on the first of six rows under the
extrapolated regions' labels where it overlaps no label placed before it, to
the right of its rule unless that would run past the plot, then to its left; a
label with no free row is left off and its rule still drawn. An x tick label
that would run into the axis's `θ off-axis` title is left off. So nothing the
plot paints overlaps another string or runs past the panel, from the stock
window's 341 px up. The rules' labels, the extrapolated regions' labels and
`monotone bound` are painted last, after every curve, band and the rug, each
on a plate of the panel's own colour, so a curve that passes under a label does
not cut through it.

**While a proposal is open.** With a camera model proposal open on the camera
shown and its fit successful, the plot compares the current camera with the
proposed one
([`projection_plot.rs`](../../crates/sfm-explorer/src/intrinsics_detail/projection_plot.rs),
`Comparison`):

- **Both cameras on r(θ) and Δr(θ).** The current camera is drawn in a neutral
  grey, wider, and the proposed one in the accent blue on top of it, so where
  the two agree the grey shows either side of the blue. Each is solid inside its
  own trusted bound and dotted past it, and each camera's extrapolated region
  is shaded in its own colour, labelled `current extrapolated past 84.1°` and
  `proposed extrapolated past …°`; a spline proposal has no bound, so the
  current camera's shading at 84° and the proposed camera's reach to the image
  circle are both visible. Each residual is against its own camera's ideal map;
  the dashed ideal is the current camera's. Both y axes are scaled to the two
  cameras' trusted samples. The x axis runs to the larger of the two cameras'
  corner angles.
- **Rules.** The current camera's rules, plus `fit` at the fit's largest angle
  and `proposed spline domain` at the proposed camera's domain end where it has
  one.
- **A third plot, `Change (px)`**: the proposed radius minus the current one,
  each measured from its own principal point, on one ladder of angles shared by
  the two cameras ([`derived.rs`](../../crates/sfm-explorer/src/intrinsics_detail/derived.rs),
  `ChangeProfile`). The line is the mean over 32 azimuths and the band their
  spread, so a dropped `fx ≠ fy` shows as the band's width and a fitting error
  as the line's departure from zero inside the fit's angle. Past the smaller of
  the two cameras' trusted bounds the line is dotted, since there it shows how
  far the proposed camera departs from where the current one was going, and the
  y axis is scaled to the angles inside that bound. Where the monotonicity
  constraint bound (`MonotoneConstraint::range_deg`), a purple bar along the
  plot's θ axis marks the range, at least 4 px wide, labelled `monotone bound`,
  so a departure there reads as the constraint rather than as a poor fit.
- **The observation rug** under the shared axis's labels: one tick per
  observation of the camera's images at its incidence angle under the current
  camera, binned a screen column at a time with the column's opacity growing
  with its count, and drawn in the extrapolated colour past the current camera's
  trusted bound. The caption counts them: `Rug: 1943 observations of this
  camera's images, at their angle under the current model; 278 past 84.2°.`
  The angles are read once when the proposal opens. The rug is drawn while a
  proposal is open on the camera whether or not its fit succeeded.
- **The key and captions** read `grey: current · blue: proposed · dashed:
  ideal r = f·θ (current)`, the current camera's shading caption, the proposed
  camera's bound (or that it is trusted at every angle the frame reaches), and
  a line saying what the change plot draws and the fit's largest angle.

A refused fit has no proposed camera, and the plot draws the current camera
alone, with the rug.

### 5. Extrinsics

Shown only when `selected_image` is `Some` — which, by the coupling invariant,
means the selected image uses the camera above. Header:
`Pose · IMG_0001.jpg`.

The image name in the header is drawn as a link and is an image target, as a
thumbnail is ([interaction-rules.md](interaction-rules.md)). Click: G1, which
keeps the image selected, since it is the selected one. Ctrl-click: G1, which
clears the image. Double-click: G2, enter camera view through the image, as
a double-click on a thumbnail or a Scene tree image row does, so the link
takes the 3D view to the camera whose pose the block prints.

| Block | Content |
|-------|---------|
| Rotation `R` | 3×3, world-to-camera |
| Translation `t` | 3-vector, world-to-camera |
| `[R \| t]` | the 3×4 pose matrix, as one grid, `Copy`-able |
| Quaternion | `w, x, y, z` |
| Camera centre `C` | `−Rᵀt`, in scene units, suffixed with `metadata.world_space_unit` when the file names one |
| Axes in world | `right`, `up`, `forward` = `Rᵀe₀`, `Rᵀe₁`, `−Rᵀe₂` |
| `P = K · S · [R \| t]` | 3×4, **perspective models only** — for fisheye and equirectangular models the row is replaced by `Not a linear projection — this model has no 3×4 P` rather than being silently omitted or, worse, printed anyway. `K` is the image's own, its camera's with its intrinsic adjustment applied, so `P` projects into this photograph; the panel's parameter rows above stay the shared camera's |

A caption states the convention once — *world-to-camera, canonical `.sfmr` frame:
Z-up world, camera looks down −Z with +Y up* — naming
`specs/formats/sfmr-file-format.md`. This is the block most likely to be pasted
into someone else's code, so it says which frame it is in. (Named, not linked:
egui's `hyperlink_to` opens a URL, and a repo-relative spec path is not one.)

**The node transform.** A reconstruction node can carry a similarity transform
from an in-GUI `Align to…` ([scene-graph.md](scene-graph.md) § "Node
Transforms and Alignment"), and what the viewport draws is then *not* the stored
pose. The panel shows the **stored** pose by default, because that is what the
file holds and what a user comparing against the CLI expects. When the node's
transform is not identity, a toggle appears above the block —
`[ stored | × node transform ]` — and the header gains a `(transformed)` marker
while the second is active. Showing one silently would make the panel wrong half
the time, in a way nobody would notice.

`sfmtool_sfmr_format::{RigFrameData, RigsMetadata, RigDefinition,
FramesMetadata}` are re-exported from `sfmtool-core`, beside `THUMBNAIL_SIZE`
and for the same reason: `ImageSet::rig_frame_data` is a public field whose
type nothing downstream could otherwise name, so reading — or building — a rig
meant depending on `sfmtool-sfmr-format` directly.

**Rigs.** When `recon.rig_frame_data` is present, a further block, headed
"Rig and frame" so that the heading and the row beneath it are not the same word
twice running:

| Row | Source |
|-----|--------|
| Rig | the name of the rig whose sensor span contains `s = image_sensor_indexes[i]` |
| Sensor | `sensor_names[s − sensor_offset]` of that rig, index `s`, and `(reference sensor)` when this image's sensor is it |
| Frame | `image_frame_indexes[i]`, and the number of images in that frame |
| `sensor_from_rig` | rotation + translation, or `identity (reference sensor)` |

`image_sensor_indexes` holds a **global** sensor index while `sensor_names` is
per rig, so the rig is the one whose `[sensor_offset, sensor_offset +
sensor_count)` span contains `s` and the name sits at `s − sensor_offset` within
it — the same arithmetic `sfm inspect`'s rig section does
(`src/sfmtool/analyze/summary.py`). Found by span rather than through the
frame's `rig_indexes`, so a file whose two disagree still names the sensor it
actually has instead of indexing into the wrong rig's list; `rig_indexes` is the
fallback when no span claims `s`.

The `(reference sensor)` marker rides the **Sensor** row rather than the Rig
row: it is a statement about which sensor this image came from, and
`kerry_park · (reference sensor)` on a row that names the rig reads as a claim
about the rig. The `sensor_from_rig` row collapses to
`identity (reference sensor)` only when the stored quaternion and translation
really are the identity — a file storing something else for its reference sensor
gets the numbers, since claiming an identity that is not there would hide
exactly the corruption worth seeing.

This is the part of "extrinsics" that a rig dataset actually needs and that
nothing else in the viewer surfaces.

### Response type

The panel is nearly read-only; it reports navigation and the one edit it
offers, which the dock turns into a proposal, and the proposal's two endings:

```rust
pub struct IntrinsicsDetailResponse {
    /// The user clicked the image name in the extrinsics header, or a bin of
    /// a per-image histogram, which selects one of the bin's images.
    pub select_image: Option<ImageRef>,
    /// Which of G1's clicks made `select_image`.
    pub(crate) click: Click,
    /// The user double-clicked the image name in the extrinsics header, which
    /// enters camera view through that image (G2).
    pub(crate) request_camera_view: Option<ImageRef>,
    /// The image a click on the per-image histogram bin under the pointer
    /// would select, for the other panels to highlight.
    pub(crate) hovered_image: Option<ImageRef>,
    /// The user clicked `Switch Model…` for this camera.
    pub(crate) switch_model: Option<CameraRef>,
    /// The user ended the proposal shown: Apply, or Cancel or `Escape`.
    pub(crate) proposal: Option<(CameraRef, ProposalAction)>,
    pub has_pointer: bool,
}
```

`show` takes the open proposal, `Option<&mut CameraModelProposal>`, and the
sentence `Switch Model…` is greyed with, both read by the dock before it
borrows the node. While the panel has the pointer the dock sets
`AppState::hovered_image` to `hovered_image` and clears `hovered_point`. It
passes `select_image` with its `click` to `AppState::click_image`, and
`request_camera_view` to the look-through every panel's image double-click
uses, which ends a held camera move first.

---

## Cross-panel effects of a camera selection

Selecting a camera is a statement about a *set* of images, and the rest of the
viewer should say so:

- **3D viewport** — every frustum whose image uses the selected camera is drawn
  in the "sibling" colour — a violet, `scene::SIBLING_HIGHLIGHT_RGB`, declared
  once and shared with the browser — reusing the per-frustum colour channel the
  selected-track highlight already occupies (`camera-views.md` § "Selection
  highlighting"). Like every other highlight it is written at full alpha, which
  is what keeps a node tint from dragging it toward the tint colour.
  The selected image itself keeps its own stronger highlight.
  The two highlights can coexist because they are ranked, not mixed: selected
  image > selected-track member > selected-camera sibling.
- **Image Browser** — the same set gets a thin border in the same colour.
- **Scene Graph** — the camera row is highlighted, and (already, by the
  invariant) so is the selected image's row.
- **Viewport HUD** — unchanged. The HUD owns 3D *display controls*
  ([viewport-hud.md](viewport-hud.md)); a selection is not one.

For a single-camera reconstruction this highlights everything, which is correct
and also uninformative, so it is suppressed when every image in the node uses
the selected camera.

---

## Behaviour by camera model

The one table to check an implementation against:

| Model family | Axes / rings | Distortion field | Radial plot reference | `P` |
|--------------|--------------|------------------|-----------------------|-----|
| Pinhole, SimplePinhole | straight, evenly spaced ticks, to <90° | suppressed (`has_distortion` false) | `f·tan θ`, residual ≡ 0 | yes |
| SimpleRadial, Radial | straight, ticks bunch, to <90° | shown | `f·tan θ` | yes |
| OpenCV, FullOpenCV | bent by the tangential terms, to <90° | shown | `f·tan θ` | yes |
| SfmtoolPinhole | straight, ticks bunch, to <90° | shown; domain contour at `atan(ρ_max)` | `f·tan θ` | yes |
| SimpleRadialFisheye, RadialFisheye, OpenCVFisheye | straight, ticks bunch, past 90° | shown | `f·θ` | no |
| ThinPrismFisheye, RadTanThinPrismFisheye | bent, past 90° | shown, azimuth band on the plot | `f·θ` | no |
| SimpleFisheye, Fisheye | straight, evenly spaced ticks | suppressed | `f·θ`, residual ≡ 0 | no |
| SfmtoolFisheye | straight, ticks bunch; domain contour at `θ_max` | shown | `f·θ` | no |
| Equirectangular | linear in lon/lat, ladder to ±180°/±90° | suppressed | identity, residual ≡ 0 | no |

Every model with zero-valued distortion coefficients falls into its family's
"suppressed" row via `has_distortion()`, including a spline model whose spline is
inactive — the kernels short-circuit those to the exact base arithmetic, so
reporting distortion for them would be a lie the projection does not tell.

**What a circular fisheye does to the far end of the table.** Past
`FISHEYE_BLEND_START_RAD` the polynomial fisheye models' `undistort_to_ray`
blends toward the identity ray rather than inverting an unreliable polynomial
(`blend_fisheye_ray`, and the caveat § "Testing" names). That threshold is 90°
of *distorted radius* `r_d`, not an incidence angle: where it lands in incidence
angle is per-camera, and is exactly what `trustworthy_max_theta_deg` reports —
**84.1°** on `kerry_park`'s camera 0, an `OPENCV_FISHEYE` with `f = 129.15`
px/rad over a 480 × 480 frame.

Inside that angle `kerry_park`'s round trip is exact; outside it the round trip
drifts, and the forward map itself turns over and folds — at θ = 132.7° it puts
the ray 8.8 px from the principal point where the equidistant ideal puts it at
299 px, and beyond that it refuses the ray altogether. Every reading taken at
the **corners** of such a frame is therefore in that regime: `max_off_axis`
reads 150.5°, `diagonal` 301.0°, and the distortion field's unfiltered maximum
272.7 px against the 13.0 px inside the bound. Those are the honest output of
the definitions above, and they describe the black corners outside the lens
circle rather than the lens. The `horizontal` / `vertical` pair, swept through
the mid-edges, is the reading that answers "is this fisheye really 180°?" for
such a camera: 212.9° on `kerry_park`.

---

## Performance and caching

Nothing here is per-frame work if it is cached correctly, and all of it is
expensive enough to matter if it is not: `undistort` is iterative for the OpenCV
family, and the arrow field is a few hundred round trips.

| Product | Cost | Cached on | Invalidated by |
|---------|------|-----------|----------------|
| Distortion field | `cols × rows` ray round trips | `(ImageIntrinsicsKey, LayerModel)` and the grid density: the camera, the image's whole intrinsic adjustment (its focal scale, principal-point offset, radial correction and rolling-shutter rates) and the camera's scanlines setting, so every image with a zero adjustment shares its camera's entry and each adjusted image shown has its own | camera change, grid density change, node close; a newer proposal's entries replace the camera's older proposed ones |
| Radial profile | `samples × 32 azimuths` | `CameraRef` — the sample count is a constant, so it is not part of the key | camera change, node close |
| FOV / derived rows | 4 corners + 4 edges | `CameraRef` | camera change, node close |
| Proposed derived rows and change profile | the same, for the proposed camera, and `samples × 32 azimuths` for the change | `(CameraRef, generation)`, one entry | a change of the proposal's inputs, node close |
| Change field (Image Detail) | `cols × rows` ray round trips | `(ImageIntrinsicsKey, generation, cols)`, one entry | another adjustment, a change of the proposal's inputs or the grid density, node close |
| Observation layer (Image Detail) | one reprojection per observation of the image, under each camera | `(ImageRef, generation)`, one entry | another image, a change of the proposal's inputs, node close |
| Rug, the proposal's keypoints and its outermost keypoint | one pass over the camera's images, reading each image's `.sift` file once for all three | the open proposal | read when it opens |
| Trustworthy bound | a ~360-step sweep × 8 azimuths, refined | `CameraRef` | camera change, node close |
| Axis polylines | ~1 sample per 4 panel px | `(ImageIntrinsicsKey, zoom bucket)` | camera change, zoom crossing a bucket |
| Hover readout | 1 round trip | not cached | — |

Axis polylines and the change mode's rings are the only products that depend
on the *view*, and they are bucketed by zoom (powers of two) rather than
recomputed continuously, so a pinch gesture does not rebuild them 60 times a
second. Caches are dropped by `forget_recon` alongside the panels' textures.

Because the layer is independent of `OverlayMode`, its cost is *additive* to
a feature mode's rather than replacing it — the worst case is 5000 heatmap
circles plus the intrinsics layer in one frame. That is fine, and it is fine for
a structural reason worth stating: the layer's draw cost depends only on grid
density and polyline sampling, both bounded by the panel's pixel count and
neither by the feature count. The one exception is the change mode's
observation layer, which draws one keypoint and two lines per observation of
the image, as the feature overlay draws one mark per feature.

The largest realistic camera count is a per-image-intrinsics solve, so caches
are keyed by `CameraRef` (and the layer's by `LayerModel`, the current camera
or an open proposal's proposed camera by its generation) and hold at most a
handful of entries — a plain `HashMap` with no eviction beyond a proposed
entry's replacement, cleared on node close.

---

## Testing

The tests follow the crate's split — pure maths in `sfmtool-core`, headless
egui frames for panels, real windows only for what needs one. They live in:

- [`sfmtool-core/src/camera/report/tests.rs`](../../crates/sfmtool-core/src/camera/report/tests.rs)
  — the `camera::report` maths;
- [`scene_graph/tests.rs`](../../crates/sfm-explorer/src/scene_graph/tests.rs)
  — the two groups, the row counts, the selection coupling and the sibling set;
- [`scene_renderer/upload/tests.rs`](../../crates/sfm-explorer/src/scene_renderer/upload/tests.rs)
  — `frustum_colors`;
- [`intrinsics_detail/tests.rs`](../../crates/sfm-explorer/src/intrinsics_detail/tests.rs)
  and
  [`intrinsics_detail/projection_plot/tests.rs`](../../crates/sfm-explorer/src/intrinsics_detail/projection_plot/tests.rs)
  — the Camera Intrinsics panel and its projection plot;
- [`image_detail/intrinsics/tests.rs`](../../crates/sfm-explorer/src/image_detail/intrinsics/tests.rs)
  — the overlay layer, its popup, the hover readout and the composed tooltip.

**`sfmtool-core`, `camera::report` unit tests** (no GUI, runs everywhere):
- `field_of_view` on a known pinhole matches the closed form
  `2·atan(w / 2fx)`; on `SimpleFisheye` with `f = w/π` gives 180°
  edge-to-edge; at `f = w/2π` gives 183.35° rather than the folded 176.65°,
  and on a full panorama 360° × 180°.
- `radial_profile`'s reference curve equals the actual curve, to `1e-12`, for
  every model whose `has_distortion()` is false — one case per registry variant,
  asserted complete against `MODEL_COUNT` the way the registry's own corpus is.
- `distortion_field` is identically zero for those same models, and non-zero
  and radially symmetric for `SimpleRadial` with `k1 < 0`.
- `displacement_at` reproduces `distortion_field` exactly at every node of a
  grid — the two are one arithmetic, since the field is defined in terms of it —
  and is zero for every model that is its own ideal map.
- Round trip: `ray_to_pixel(pixel_to_ray(u)) ≈ u` at every grid node used by the
  field, which is what makes the arrows meaningful at all.
- `equiv_focal_length_35mm` returns `None` for every fisheye and equirectangular
  model.
- `parameter_names()` is a permutation of the keys `SfmrCamera::from` writes,
  for every variant — the property that keeps the table from silently dropping a
  parameter when a model gains one.
- `trustworthy_max_theta_deg` is `None` for every model in the undistorted
  corpus (the same `MODEL_COUNT`-complete corpus), and `Some` for exactly the
  four polynomial fisheye models in the distorted one, whose
  `SIMPLE_RADIAL_FISHEYE` has `k1 > 0` and so never folds — the classification
  written down twice, once as the function's exhaustive `match` and once as a
  list of model names, and compared. The bound itself is checked two ways: on a
  monotone lens the distorted radius at the reported angle is
  `FISHEYE_BLEND_START_RAD` and the round trip is exact just inside it and
  wrong outside; on a `k1 < 0` lens that folds first it is the closed-form peak
  `θ = 1/√(3|k1|)`. A `SIMPLE_RADIAL_FISHEYE` with `k1 = −0.1` is bounded at
  that peak, and one whose peak falls past 180° is not bounded.
- `off_axis_angle_deg` at the four corners is `FieldOfView::max_off_axis` for
  every model but the equirectangular one, is zero at the principal point rather
  than at the image centre, and matches `atan(r/f)` on a pinhole; every
  `DistortionSample::theta_deg` equals it at that sample's grid node.

No model is exempt from either property, `THIN_PRISM_FISHEYE` and
`RAD_TAN_THIN_PRISM_FISHEYE` included. Each of their kernels has a theta-space
core that both entry points call with the coordinates they hold: the
perspective entry point converts `(tan θ·dx, …)` into that space first, and the
ray entry point behind `CameraModel::distort_ray` forms the equidistant
`(θ·dx, θ·dy)` straight from the ray direction. Neither path converts twice,
so zero coefficients leave every grid node where the ideal map puts it.

Two caveats remain, both named in the tests rather than left implicit:

- The round trip holds for the polynomial fisheye models only inside
  `trustworthy_max_theta_deg`, because `undistort_to_ray` blends them toward
  the identity ray past `FISHEYE_BLEND_START_RAD` (`blend_fisheye_ray`) rather
  than inverting an unreliable polynomial. That is a deliberate, documented
  approximation, so the round-trip test uses a narrower fisheye fixture instead
  of asserting something the code does not claim.
- The zero residual is to `1e-12` px, not bit for bit: the fisheye kernels do
  not all group the `θ · direction · f` product the same way, so no single
  spelling of the ideal map can match every one of them exactly.

**`sfm-explorer` lib tests** (headless, `Context::run_ui`, the
`track_view/body/tests.rs` pattern):
- The selection coupling, one test per row of the truth table, driven through
  `AppState::select_image` / `select_camera` with no UI at all (in
  `scene_graph/tests.rs`).
- `scene_graph/tests.rs`: the group renders with the right label and count; a
  click on a camera row emits `select_camera` and a double-click emits
  `zoom_to_camera`; the group is expanded by default at 2 cameras and collapsed
  at 5; a camera used by no image renders `0 images`.
- The reconstruction row shows all three counts at a comfortable panel width and
  elides them in the specified order — cameras, then images — as the width
  shrinks, restoring them when it grows back.
- The camera rows raise no cross-panel hover — the two hover fields stay `None`
  with the pointer resting on one — and the group row draws no eye (counted as
  glyphs painted, so an eye added by accident is caught rather than merely
  unasserted).
- The sibling set is the images sharing the selected camera, empty for a camera
  in another node, and empty when *every* image in the node uses it; and on the
  renderer side `frustum_colors` resolves an image that is selected *and* in
  the track *and* a sibling to the strongest of the three, with all three
  written at the full alpha the tint exempts.
- The per-image statistics, in `intrinsics_detail/tests.rs`: a camera that
  varies nothing per image, a scanlines setting alone included, has no `per
  image` line or row; on the seoul_bull ground truth `_v02`, whose
  `SFMTOOL_PINHOLE` camera varies all four, each row sits beside what it
  adjusts in the specified order, and the numbers are the file's, worked out
  in the test from the images themselves, in the panel's units, the focal's
  mean the geometric one; with its radial correction and rates dropped the
  line names them as not varied, and on the Kerry Park `OPENCV_FISHEYE` with
  focal and principal point it names them as not on the model and puts the
  focal row after `focal_length_y`; a varied parameter whose values are all
  zero reads as zeros; at 341, 482 and 1800 px nothing above `K` overlaps or
  runs past the edge, without a proposal and with one, when the statistics
  are in the current table alone. The arithmetic of the statistics is tested
  in core, in
  [`image_adjustment_statistics/tests.rs`](../../crates/sfmtool-core/src/reconstruction/image_adjustment_statistics/tests.rs),
  the focal's mean against what `drop_image_adjustments` folds.
- The per-image histograms, in the same file and, for the bins themselves, in
  [`histogram/tests.rs`](../../crates/sfm-explorer/src/histogram/tests.rs):
  the bins' edges are multiples of the nearest ladder step and run past both
  two-standard-deviation bounds,
  a value on an edge is in the bin above it, two images bin apart, values all
  equal (zeros among them) make one bin centred on them, a value that is not
  a number is in no bin, and an outlier sits alone in its bin; repeated clicks
  step through a bin's images; the bins of the selected and the hovered image
  are marked, and no others, over the height of the plot; on the seoul_bull ground truth `_v02` each of
  the eight varied components has a histogram of all 17 images whose dashed
  bounds leave out exactly the images its row counts past 2 sd, the focal's
  mapped back from `ln(1 + s)`, and the panel draws a named bin for each
  non-empty one; at 341 and 482 px the histograms are under their statistics
  and at 1800 px beside them, and at all three no string is painted over a bin
  and no bin runs past the edge; and hovering a bin lists its images with
  their values, names the image a click selects and raises it as the hovered
  image, a click selects it and a second click the bin's next image. With a
  Switch Camera Model proposal open, `get_widgets` lists each bin once and
  enabled, and no widget both enabled and greyed, in `mcp/tests/names.rs`.
- A camera row's per-image tag and its tooltip line, in
  `scene_graph/cameras/tests.rs`, and the tag on a painted row beside a
  camera whose row is unchanged, in `scene_graph/tests.rs`.
- The Camera Intrinsics panel renders its empty state with no selection, its
  populated state with one, and the extrinsics block only when an image is
  selected; the `P` row is absent for a fisheye fixture, replaced by the
  statement.
  Two of its assertions are numeric rather than textual, because the two places
  a sign error produces a plausible-looking matrix are exactly there: `P` is
  checked by projecting a real point through it and comparing against the
  camera's own `ray_to_pixel` (and against `K · [R|t]`, which must *not* match),
  and the transformed pose against `Se3Transform::apply_to_camera_pose` and the
  transform's own action on the camera centre.
- The projection plot, in two places. What it *says* comes off the frame's
  galleys like everything else above: both axis titles, the ideal map named by
  family (`f·tan θ` / `f·θ` / itself), the edge and corner rules carrying the
  same angles the derived table does, the extrapolation label and caption on a
  bounded model and neither on an unbounded one, the band's legend only when
  there is a band, and the no-distortion banner naming each of its three
  families. What it *decides* is tested without a frame, in
  `projection_plot/tests.rs`: which rules it drew (one `edge` on a square
  frame, `h edge` / `v edge` on a portrait one, the 90° asymptote only when
  the axis reaches it, a spline model's domain end in the axis's own units),
  that the radial scale bounded to the trustworthy samples is materially
  smaller than the unbounded one, that the residual's range always contains
  zero and is never zero-width, and that a tick at zero never renders as `-0`.
- The intrinsics layer composes, over **every** `OverlayMode` rather than over
  `Features` alone: a whole `ImageDetail::show` frame is run twice per mode, and
  every shape the mode painted on its own is still there, unmoved, with the
  layer on underneath it — while the frame as a whole has gained shapes.
  Two things that test found out the hard way, both worth knowing before writing
  another like it: `SfmrReconstruction::demo` relaxes its points from a random
  start, so both frames must come from **one** reconstruction or the heatmap
  modes' value ranges differ for reasons having nothing to do with the layer;
  and a `Shape::Text`'s debug form carries its glyphs' atlas UVs, which the
  layer moves by rasterizing `°`, `·` and `×` before the colorbar's labels reach
  the atlas — so text is compared by position and string, not by debug form.
- `I` over the panel toggles the layer, is a toggle rather than a latch, and
  does nothing with the pointer outside the panel or while a text input
  elsewhere has the keyboard. Driven through the same whole
  frame, which needs a warm-up pass first: egui resolves hover against the
  previous pass's widget rects, so on a fresh context's first frame nothing is
  hovered and neither `I` nor the panel's existing `Z` would fire.
- The same frame with the dock's before/after snapshot around it records
  `Intrinsics off` as `User`, and a frame that changed nothing records nothing —
  the differ decides, not the widget
  ([mcp-server.md](mcp-server.md) § "`get_image_detail_display` /
  `set_image_detail_display`").
- The layer's settings popup shows the `No distortion` line instead of the
  distortion row for a pinhole fixture, and its footer names the domain its
  maximum was taken over for a bounded model and not for an unbounded one.
- The composed tooltip, all four ways: the feature line alone with the layer
  off — which must be byte for byte the tooltip the panel draws with no
  readout, the regression a composed tooltip most plausibly breaks — the readout below it
  with the layer on, the readout alone off a feature, and nothing at all with
  neither.
- What the layer *decides*, without a frame, since no painted string shows any
  of it: the tick ladder coarsens with the camera and refines with the zoom; a
  radial model's axes stay straight while its ticks bunch; the axis sweep stays
  monotone in radius across a fold; ticks and rings stay inside the trustworthy
  bound while the axes carry a flagged tail past it; the auto scale fitted to
  the lens exceeds the one fitted to the fold, holds still under zoom, and never
  lets an arrow outgrow its cell; and the offset label appears only off centre.
- The node-transform toggle appears only when the node transform is
  non-identity.
- The header's identity line, in `intrinsics_detail/tests.rs`: from 482 down
  to 328 px it wraps between its parts, with no line starting with a `·`; with
  the seoul_bull ground truth `_v02`'s own file name as the node label, at 341,
  482 and 1800 px nothing above `Parameters` overlaps or runs past the edge and
  the camera number, model and both buttons are painted, the label shortened
  in its middle at 341 px and whole at 1800 px; and hovering the shortened
  label shows it whole.
- The header offers `Switch Model…` and no `Refit spline…`; a spline camera's
  proposal shows the refit's controls (the model as the refit, Coefficients and
  Spline domain each with `now`, no Fit to θ), the fit's line and the two
  cameras under `Current` and `Proposed`; a change of model shows Fit to θ with
  its default; Apply, Cancel and `Escape` are reported for the camera shown;
  and the proposed camera's derived report is cached apart from the current
  one's and dropped with the node. A camera row's context menu offers `Switch
  Camera Model…`, greyed on another camera while a proposal is open (in
  `scene_graph/tests.rs`). The proposal's own behaviour is tested in
  `camera_model_proposal/tests.rs`
  ([edits/switch-camera-model.md](edits/switch-camera-model.md) § "Testing").
- The comparison, on a fixture that is the demo scene seen through the Kerry
  Park `OPENCV_FISHEYE` with one point per image 95° off its axis
  (`camera_model_proposal::tests::fisheye_node`): with a proposal open the plot
  draws the grey and blue key, the change plot, the `fit` and `proposed spline
  domain` rules and the rug's caption with one tick per observation, and
  without one none of them; the caption counts the observations past the
  current camera's bound; and at 341, 482 and 1800 px no string the panel paints
  overlaps another or runs past its right edge. In `projection_plot/tests.rs`:
  a camera compared with itself changes nothing; an exact fit's change is zero
  inside the fit's angle; on Kerry Park the change stays near zero inside the
  fit and the dropped aspect is the band's width; the comparison's rules sit at
  the fit's angle and the proposed domain end; the rug keeps every observation
  and flags those past the bound; a rule label takes the first free row and
  stays on the plot; the change plot labels the monotone range only when
  the constraint bound; and the rules' and regions' labels and `monotone
  bound` are painted after every curve, each over a plate.
- The observation comparison and the Preview retriangulation checkbox, on the
  same fixture: `Comparing the observations…` until the proposal's job has
  switched the camera, then the comparison under each model and past the
  trusted bound beside the checkbox, all of it inside the panel and apart from
  the rest at 341, 482 and 1800 px (the test fails with the comparison's lines
  left unwrapped); and the comparison's lines in their words, `n/a` for a side
  with no number.
- The Change to proposed field, in `image_detail/intrinsics/tests.rs`: with a
  proposal open the frame paints the change legend, the nodes past the bound,
  a ring of the proposed camera's and the observation layer's legend, and the
  distortion field's legend once the mode is set back; with no proposal the
  change mode draws the distortion field; the layer cache keeps the proposed
  camera's entry apart from the current camera's, and `Axes on current model`
  draws the current camera's trusted-bound contour; the change field has
  arrows only inside the current camera's bound, under a pixel on Kerry Park,
  and rings every 5° from 85° to the proposed camera's corner; the popup offers
  `Field` and `Axes on current model` only with a proposal; and the legend stays
  inside the panel at 341, 482 and 1800 px. A ring label is moved inward to
  fit the panel and left off where it would touch another label; on a frame at
  341, 482 and 900 px, with the axes on either camera, every ring label is
  inside the panel and overlaps no other label.

**Fixtures.** `kerry_park` is the rig case (2 fisheyes, 24 frames) and
`seoul_bull_sculpture` the ordinary single-camera one; the model-family coverage
comes from synthetic `CameraIntrinsics` values in the core tests rather than
from datasets, since no checked-in dataset exercises thin-prism or
equirectangular.

Nothing here has a windowed (`ui_basic`) test of its own, since none of it
depends on real OS input the way the context menu does. The HUD's
`Camera Images` layer check box is one of the three that
`hud_layer_toggles_are_present_and_checked_once_a_scene_is_loaded` finds by
name.

---

## Deliberately out of scope

- **Typing intrinsics.** A panel that let you type a focal length would
  immediately raise the question of what it means for the loaded file.
  Intrinsics change here only as a fit: `Switch Model…` fits the camera to
  another model, or refits a spline camera's spline, as a proposal applied as a
  version of the node, and refining a camera against the observations is the
  Bundle Adjust edit's.
- **Comparing two cameras side by side.** Real for rig work (how do the two
  kerry_park fisheyes differ?), but it needs a second selection and a diff
  presentation, and it is a poor reason to complicate the first version.
- **Undistorted preview** in the Image Detail panel. `sfm undistort` exists, the
  distorted-frustum path already renders the corrected geometry in 3D, and a
  full remap per frame in a 2D panel is a different feature with a different
  cost.
- **A per-camera image list** inside the intrinsics group. The sibling highlight
  in the browser answers "which images" better than a nested list would, and
  nesting a virtualized list inside a group inside a node is a layout the tree
  does not do.

---

## Decisions

**A camera's per-image values are stated as statistics beside its shared
parameters** (2026-11-01, revising the decision of 2026-10-25 below). The
Camera Intrinsics panel shows every per-image parameter the camera varies as
the statistics of its images' values, in the Parameters table beside the
shared parameter it adjusts, not in a section of its own and not hidden
(§ "2. Parameters"). Statistics over the whole camera are a statement about
the camera, not about one image, and each row is marked `per image` and its
label drawn weak, so it does not read as a shared parameter; the line under
the heading names what varies, what does not and what the model cannot carry,
so a parameter left out is not mistaken for one that varies with all its
values zero. The rates are shown in milliradians per short side of readout,
the unit Image Detail's legend states one image's rates in, so the panel and
the legend never show one quantity in two units; the file stores radians per
short side, and MCP reports that stored unit with the display unit and its
factor of 1000 beside it. They are not shown per frame of readout, which would
need a scanline count the file does not hold. The
focal's mean is the geometric mean of `1 + s`, the value the bundle
adjustment re-centres to and a drop folds, so the panel's mean is the one an
operation acts on. A camera that varies nothing per image keeps the table it
always had. Switch Camera Model's proposal offers to drop each parameter
([edits/switch-camera-model.md](edits/switch-camera-model.md) § "Dropping
per-image parameters").

**A per-image histogram's bin selects one image per click** (2026-11-01). Each
`per image` row draws a histogram of its values (§ "2. Parameters"), and a
click on a bin selects one of its images, stepping through them on repeated
clicks, rather than all of them: the viewer's selection is one image, which the
selection coupling, Image Detail, the pose block and every other panel are
built on, and a selection of several images is a model of its own that a
histogram is a poor reason to introduce. Stepping through a bin reaches every
image in it, and an outlier, which is what a person usually clicks, is alone in
its bin. For the same reason a hovered bin raises one image as the hovered
image, the one a click would select, which the tooltip names. The focal is
binned as `s`, the number its minimum and maximum are, with the mean and the
two-standard-deviation bounds mapped back from `ln(1 + s)`, so the images past
the dashed lines are exactly the ones the row counts.

**An image's adjustment is stated in Image Detail's legend** (2026-10-25,
revised 2026-11-01 above). The viewer shows one image's intrinsic adjustment
in the intrinsics layer's legend, and only when the image's camera varies some
parameter per image. Image Detail is where one photograph is looked at through
its lens, and the layer already draws the principal point the adjustment
moves, so the number sits beside the mark it explains. The Camera Intrinsics
panel shows the shared camera with the statistics of all its images' values
beside it, and states no one image's value; its pose block does read the
image's own `K` for `P`, since `P` is a statement about this photograph.
Stating the value only for a camera that lists per-image parameters keeps
every existing file's legend unchanged, and stating a zero adjustment as zero,
rather than leaving the line out, says that the parameter is varied and this
image's happens to be zero. MCP's `get_camera_image` reports the same numbers.

**The lens corrections are stated in the same legend** (2026-10-29). An
image's radial correction and rolling-shutter rates are two more lines of that
legend, by the same rule. The radial correction is quoted as its two stored
coefficients and as its value at the spline's domain end in pixels, since the
coefficients are in units of the normalized radius and do not say on their own
how far a pixel moves; the second coefficient is that value, so the pixel
figure is it times the image's focal. The rates are quoted in milliradians per
short side of readout, the stored unit scaled so that a rate of the measured
size reads as a few units, with the scanlines setting they are read on. `P`
stays `K · S · [R | t]`, a linear map that leaves out every distortion, the
corrections included.

**Independent layer, not an `OverlayMode` variant** (2026-08-23). The first
draft made the intrinsics overlay an eighth exclusive mode, matching the
existing toolbar. Settled the other way: the questions worth asking are the
joint ones — whether keypoints crowd the distorted rim, whether the
reprojection-error heatmap is hot where the distortion field is largest — and an
exclusive mode turns each of those into flipping back and forth from memory. The
cost is the compositing the layer has to specify (z-order, a colour that
survives an arbitrary colormap underneath, one composed tooltip), which
§ "Compositing with the feature layers" and § "Hover: one tooltip, composed"
carry. `OverlayMode` is left untouched.

**Three counts on the reconstruction row** (2026-08-23).
`1.2M pts · 243 imgs · 2 cams` rather than two. The objection was width
— it is the longest row in a panel that defaults to 18% of the window — and the
answer is that the camera count is the first thing dropped when the row cannot
fit it, not that it goes unsaid. See § "Terminology" for the elision order.

**The distortion auto-scale stays per camera** (2026-08-23). The exaggeration is
computed per camera rather than fixed across the reconstruction, so switching
between two cameras with different distortion magnitudes does change the arrow
scale under the user. That is the intended behaviour: each camera is scaled to
show *its own* distortion legibly, which is what the arrows are for, and the
legend states the scale on every frame so the change is never silent. Fixing one
scale across a reconstruction would make the milder camera's field invisible in
order to keep a comparison nobody asked for. It is computed per camera and not
per frame, so it never flickers.

**Double-click on a camera row zooms the viewport** (2026-08-23). It fits every
image using that camera — for a rig, one sensor's whole trajectory in a single
gesture, which nothing else in the viewer does. The objection was that it makes
a third double-click target in one tree (node → zoom to node, image → camera
view); accepted anyway, because the three targets are consistent rather than
arbitrary: double-clicking a row frames what that row denotes, and a camera row
denotes a set of images.
