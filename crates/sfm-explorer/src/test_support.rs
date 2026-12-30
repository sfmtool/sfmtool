// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Helpers shared by the headless UI tests.

use crate::action_log::ActionLog;
use crate::progress::Detail;
use crate::window::{MonitorInfo, WindowChange, WindowError, WindowHost, WindowInfo, WindowState};
use sfmtool_core::progress::Progress;

/// A [`WindowHost`] with no window behind it: it records the primitives it was
/// asked for, in order, and reports what it then is.
///
/// Lives here rather than in one test module because two need it — `mcp::tests`
/// for the tools, and `layout::tests` because applying a document and drawing
/// the Panels menu both take a host. Recording the *primitives* is the point:
/// the application order is [`WindowHost::apply`]'s provided body, so a test
/// asserting the sequence is asserting the real rule rather than a fake's
/// re-implementation of it.
///
/// The three flags are kept apart rather than collapsed, because a window can
/// be minimized *and* maximized at once and the collapse into one
/// [`WindowState`] is exactly what is under test.
#[derive(Debug, Clone)]
pub(crate) struct FakeWindow {
    pub(crate) minimized: bool,
    pub(crate) maximized: bool,
    pub(crate) fullscreen: bool,
    pub(crate) focused: bool,
    /// `None` stands in for a platform that will not say where a window is,
    /// and refuses a position for the same reason.
    pub(crate) position: Option<[i32; 2]>,
    pub(crate) inner_size: [u32; 2],
    /// A size it will not go below, standing in for whatever a real platform
    /// does to a request it will not honour: clamped, not refused, so that the
    /// read-back has something to differ from the request about.
    pub(crate) minimum: [u32; 2],
    /// Whether it lets an application take focus.
    pub(crate) focusable: bool,
    /// The monitors it reports, the current one first.
    pub(crate) monitors: Vec<MonitorInfo>,
    /// What it was asked, in the order it was asked.
    pub(crate) applied: Vec<String>,
}

impl Default for FakeWindow {
    fn default() -> Self {
        FakeWindow {
            minimized: false,
            maximized: false,
            fullscreen: false,
            focused: true,
            position: Some([120, 64]),
            inner_size: [1920, 1080],
            minimum: [1600, 1200],
            focusable: true,
            monitors: vec![
                MonitorInfo {
                    name: Some("DISPLAY1".to_string()),
                    position: [0, 0],
                    size: [3840, 2160],
                    scale_factor: 1.5,
                },
                MonitorInfo {
                    name: Some("DISPLAY2".to_string()),
                    position: [3840, 0],
                    size: [1920, 1080],
                    scale_factor: 1.0,
                },
            ],
            applied: Vec::new(),
        }
    }
}

impl FakeWindow {
    /// A fake showing one of the four states, everything else as default.
    pub(crate) fn in_state(state: WindowState) -> Self {
        FakeWindow {
            minimized: state == WindowState::Minimized,
            maximized: state == WindowState::Maximized,
            fullscreen: state == WindowState::Fullscreen,
            ..FakeWindow::default()
        }
    }

    pub(crate) fn info(&self) -> WindowInfo {
        WindowInfo {
            state: WindowState::of(self.minimized, self.fullscreen, self.maximized),
            focused: self.focused,
            scale_factor: 1.5,
            outer_position: self.position,
            // Inside a frame 8 px wide at the sides and bottom and 31 px at the
            // top, which is what the outer size below adds.
            inner_position: self.position.map(|[x, y]| [x + 8, y + 31]),
            outer_size: [self.inner_size[0] + 16, self.inner_size[1] + 39],
            inner_size: self.inner_size,
            monitor: self.monitors.first().cloned(),
        }
    }
}

impl WindowHost for FakeWindow {
    fn set_state(&mut self, state: WindowState) {
        self.applied.push(format!("state {}", state.wire_name()));
        match state {
            WindowState::Normal => {
                self.minimized = false;
                self.fullscreen = false;
                self.maximized = false;
            }
            WindowState::Maximized => {
                self.minimized = false;
                self.fullscreen = false;
                self.maximized = true;
            }
            WindowState::Minimized => self.minimized = true,
            WindowState::Fullscreen => {
                self.minimized = false;
                self.fullscreen = true;
            }
        }
    }

    fn set_outer_position(&mut self, [x, y]: [i32; 2]) -> Result<(), WindowError> {
        self.applied.push(format!("position {x},{y}"));
        if self.position.is_none() {
            return Err(WindowError(
                "This platform does not let an application position its own window.".to_string(),
            ));
        }
        self.position = Some([x, y]);
        Ok(())
    }

    fn set_inner_size(&mut self, [width, height]: [u32; 2]) {
        self.applied.push(format!("size {width}x{height}"));
        self.inner_size = [width.max(self.minimum[0]), height.max(self.minimum[1])];
    }

    fn focus(&mut self) {
        self.applied.push("focus".to_string());
        self.focused = self.focusable;
    }

    fn observe(&self) -> Option<(WindowInfo, Vec<MonitorInfo>)> {
        Some((self.info(), self.monitors.clone()))
    }
}

/// The host for the windowless case: there is no window here.
///
/// It refuses rather than pretending — a caller that forgot to pass a real host
/// fails loudly rather than silently exercising nothing. Every primitive is
/// unreachable, because [`WindowHost::apply`] stops at the observation.
pub(crate) struct NoWindow;

impl WindowHost for NoWindow {
    fn set_state(&mut self, _state: WindowState) {
        unreachable!("apply stops at the observation where there is no window")
    }

    fn set_outer_position(&mut self, _position: [i32; 2]) -> Result<(), WindowError> {
        unreachable!("apply stops at the observation where there is no window")
    }

    fn set_inner_size(&mut self, _size: [u32; 2]) {
        unreachable!("apply stops at the observation where there is no window")
    }

    fn focus(&mut self) {
        unreachable!("apply stops at the observation where there is no window")
    }

    fn observe(&self) -> Option<(WindowInfo, Vec<MonitorInfo>)> {
        None
    }
}

/// A change that carries nothing but geometry, for the fits and the orders.
#[allow(dead_code)] // Used by `layout::tests`; `mcp::tests` builds its own.
pub(crate) fn geometry(position: Option<[i32; 2]>, size: Option<[u32; 2]>) -> WindowChange {
    WindowChange {
        outer_position: position,
        inner_size: size,
        ..WindowChange::default()
    }
}

/// An egui context with the style the viewer's own context starts with
/// (`style::install`), for a test whose panel depends on it, such as the
/// Track Table's, which relies on scroll areas not rubber-banding.
pub(crate) fn viewer_context() -> egui::Context {
    let ctx = egui::Context::default();
    crate::style::install(&ctx);
    ctx
}

/// Run one egui frame headlessly and discard its output.
///
/// The wrapper exists for the discarding: since epaint 0.36 a
/// [`TexturesDelta`](egui::TexturesDelta) panics on drop if it still holds
/// unapplied deltas, on the grounds that a real integration losing them is a
/// bug ("texture has not been allocated yet" on a later partial update — the
/// same hazard `app.rs` documents around its `update_texture` loop). These
/// frames have no painter at all, so the deltas are dropped deliberately, which
/// is exactly the case epaint asks be spelled out with an explicit `clear`.
pub(crate) fn run_frame_headless(
    ctx: &egui::Context,
    input: egui::RawInput,
    run_ui: impl FnMut(&mut egui::Ui),
) {
    let mut output = ctx.run_ui(input, run_ui);
    output.textures_delta.clear();
}

/// Every string painted in one headless frame, in paint order.
///
/// A panel that elides its own text has to be asked what it actually drew, and
/// egui's frame output carries the galleys: laying out needs no GPU, so the
/// strings are real even with no painter behind them. Nested `Shape::Vec`s are
/// walked, since a widget's shapes arrive grouped.
pub(crate) fn painted_texts(
    ctx: &egui::Context,
    input: egui::RawInput,
    run_ui: impl FnMut(&mut egui::Ui),
) -> Vec<String> {
    let mut output = ctx.run_ui(input, run_ui);
    output.textures_delta.clear();
    output_texts(&output)
}

/// Every string a frame already run painted, for a test that needs the rest
/// of its output as well.
pub(crate) fn output_texts(output: &egui::FullOutput) -> Vec<String> {
    let mut texts = Vec::new();
    for clipped in &output.shapes {
        collect_texts(&clipped.shape, &mut texts);
    }
    texts
}

/// Every string painted in one headless frame, with where it was painted and
/// the rectangle it was clipped to.
///
/// The clip rectangle is the point of it. A `ScrollArea` clips its contents to
/// the viewport it scrolls them through, so a table header drawn *outside* one
/// carries a different clip rectangle from the rows, and the two rectangles say
/// which side of the boundary each string was drawn on. Two panels draw such a
/// table, which is why the helper is here rather than in one of them.
pub(crate) fn painted_text_rects(
    ctx: &egui::Context,
    input: egui::RawInput,
    run_ui: impl FnMut(&mut egui::Ui),
) -> Vec<PaintedText> {
    let mut output = ctx.run_ui(input, run_ui);
    output.textures_delta.clear();
    output_text_rects(&output)
}

/// Every string a frame already run painted, with where it was painted and
/// the rectangle it was clipped to, for a test that needs the rest of its
/// output as well.
pub(crate) fn output_text_rects(output: &egui::FullOutput) -> Vec<PaintedText> {
    let mut texts = Vec::new();
    for clipped in &output.shapes {
        collect_text_rects(&clipped.shape, clipped.clip_rect, &mut texts);
    }
    texts
}

/// `tab` moved into the Scene tree's node, behind it, and the Scene tree
/// brought to the front there: an arrangement a person makes by dragging.
pub(crate) fn dock_behind_the_scene_tree(
    state: &mut crate::state::AppState,
    tab: crate::dock::Tab,
) {
    use crate::dock::Tab;
    state.hide_panel(tab);
    let at = state.dock.find_tab(&Tab::SceneGraph).expect("docked");
    state
        .dock
        .leaf_mut(at.node_path())
        .expect("a tab sits in a leaf")
        .append_tab(tab);
    let at = state.dock.find_tab(&Tab::SceneGraph).expect("docked");
    let _ = state.dock.set_active_tab(at);
    assert!(state.panel_is_in_front(Tab::SceneGraph));
}

/// One string a headless frame painted.
#[derive(Debug, Clone)]
pub(crate) struct PaintedText {
    pub(crate) text: String,
    /// Where the glyphs landed, in screen coordinates.
    pub(crate) rect: egui::Rect,
    /// What the painter was clipped to when it drew them.
    pub(crate) clip: egui::Rect,
}

fn collect_text_rects(shape: &egui::Shape, clip: egui::Rect, out: &mut Vec<PaintedText>) {
    match shape {
        egui::Shape::Text(text) => out.push(PaintedText {
            text: text.galley.text().to_owned(),
            rect: egui::Rect::from_min_size(text.pos, text.galley.size()),
            clip,
        }),
        egui::Shape::Vec(shapes) => {
            for shape in shapes {
                collect_text_rects(shape, clip, out);
            }
        }
        _ => {}
    }
}

/// How one histogram bin of a frame is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BinMarks {
    /// It is outlined over the plot's height, as the selected item's is.
    pub(crate) outlined: bool,
    /// Its bar has the full colour, and a band behind it over the plot's
    /// height, as the hovered item's has.
    pub(crate) brighter: bool,
}

/// The marks of the bins a frame already run drew with
/// [`crate::histogram::show_histogram`] whose names start with `named`, left
/// to right. The context needs AccessKit on, and has to be in the visuals the
/// frame was drawn in.
pub(crate) fn output_bin_marks(
    output: &egui::FullOutput,
    ctx: &egui::Context,
    named: &str,
) -> Vec<BinMarks> {
    let full = crate::plot::Palette::resolve(&ctx.global_style().visuals).model;
    let update = output.platform_output.accesskit_update.as_ref();
    let mut bins: Vec<egui::Rect> = update
        .expect("AccessKit is on")
        .nodes
        .iter()
        .filter(|(_, node)| node.label().is_some_and(|label| label.starts_with(named)))
        .map(|(_, node)| {
            let b = node.bounds().expect("a bin has a rectangle");
            egui::Rect::from_min_max(
                egui::pos2(b.x0 as f32, b.y0 as f32),
                egui::pos2(b.x1 as f32, b.y1 as f32),
            )
        })
        .collect();
    bins.sort_by(|a, b| a.left().total_cmp(&b.left()));
    let rects = output_rects(output);
    bins.into_iter()
        .map(|bin| {
            // The bar stands on the bin's lower edge, half a point inside its
            // sides.
            let bars: Vec<&egui::epaint::RectShape> = rects
                .iter()
                .filter(|shape| {
                    (shape.rect.left() - bin.left() - 0.5).abs() < 0.1
                        && (shape.rect.right() - bin.right() + 0.5).abs() < 0.1
                        && (shape.rect.bottom() - bin.bottom()).abs() < 0.1
                })
                .collect();
            let spans_the_plot =
                |shape: &egui::epaint::RectShape| (shape.rect.top() - bin.top()).abs() < 0.1;
            // The bar is painted after the band behind it.
            let filled: Vec<_> = bars.iter().filter(|shape| shape.fill.a() > 0).collect();
            let (bar, bands) = filled.split_last().expect("a bin has a bar");
            let banded = bands.iter().any(|shape| spans_the_plot(shape));
            assert_eq!(banded, bar.fill == full, "a band without a bright bar");
            BinMarks {
                outlined: bars
                    .iter()
                    .any(|shape| shape.stroke.width > 0.0 && spans_the_plot(shape)),
                brighter: banded,
            }
        })
        .collect()
}

/// Every rectangle a frame already run painted, in paint order.
pub(crate) fn output_rects(output: &egui::FullOutput) -> Vec<egui::epaint::RectShape> {
    fn collect(shape: &egui::Shape, out: &mut Vec<egui::epaint::RectShape>) {
        match shape {
            egui::Shape::Rect(rect) => out.push(rect.clone()),
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| collect(shape, out)),
            _ => {}
        }
    }
    let mut rects = Vec::new();
    for clipped in &output.shapes {
        collect(&clipped.shape, &mut rects);
    }
    rects
}

/// The marks [`output_bin_marks`] is to read off `histogram` where the
/// `selected` item's bin is outlined and the `hovered` one's is brighter: one
/// entry per bin that holds an item, since an empty one is not drawn.
pub(crate) fn expected_bin_marks(
    histogram: &crate::histogram::Histogram,
    selected: usize,
    hovered: usize,
) -> Vec<BinMarks> {
    let holds = |bin: &[(usize, f64)], item| bin.iter().any(|&(i, _)| i == item);
    let filled = histogram.bins.iter().filter(|bin| !bin.is_empty());
    filled
        .map(|bin| BinMarks {
            outlined: holds(bin, selected),
            brighter: holds(bin, hovered),
        })
        .collect()
}

/// The rectangle each spinner a frame already run painted spans, in paint
/// order: egui paints a spinner as one open path stroked 3 points wide,
/// which no other shape a panel paints is.
pub(crate) fn output_spinner_rects(output: &egui::FullOutput) -> Vec<egui::Rect> {
    fn collect(shape: &egui::Shape, out: &mut Vec<egui::Rect>) {
        match shape {
            egui::Shape::Path(path) if !path.closed && path.stroke.width == 3.0 => {
                out.push(egui::Rect::from_points(&path.points));
            }
            egui::Shape::Vec(shapes) => {
                for shape in shapes {
                    collect(shape, out);
                }
            }
            _ => {}
        }
    }
    let mut rects = Vec::new();
    for clipped in &output.shapes {
        collect(&clipped.shape, &mut rects);
    }
    rects
}

/// Whether a frame already run asked for the next frame at once, as a
/// spinner does on every frame it is drawn in and a task's end does once.
pub(crate) fn repaints_at_once(output: &egui::FullOutput) -> bool {
    output
        .viewport_output
        .get(&egui::ViewportId::ROOT)
        .is_some_and(|viewport| viewport.repaint_delay.is_zero())
}

fn collect_texts(shape: &egui::Shape, out: &mut Vec<String>) {
    match shape {
        egui::Shape::Text(text) => out.push(text.galley.text().to_owned()),
        egui::Shape::Vec(shapes) => {
            for shape in shapes {
                collect_texts(shape, out);
            }
        }
        _ => {}
    }
}

// -- What an operation reported ------------------------------------------

/// The phase rows of one Action Log entry's breakdown: each stage's name, the
/// depth it sits at, and how many runs of it folded into the row.
///
/// Here rather than in one test module because three of them ask the same
/// question of three different operations, and a second copy would be a second
/// answer to keep in step.
pub(crate) fn phase_rows(detail: &[Detail]) -> Vec<(&str, u8, u32)> {
    detail
        .iter()
        .filter_map(|row| match row {
            Detail::Phase {
                name, depth, runs, ..
            } => Some((name.as_str(), *depth, *runs)),
            Detail::Message { .. } => None,
        })
        .collect()
}

/// What the stage called `name` said it did, or `None` when it said nothing or
/// never ran.
pub(crate) fn phase_note(detail: &[Detail], name: &str) -> Option<String> {
    detail.iter().find_map(|row| match row {
        Detail::Phase {
            name: phase, note, ..
        } if *phase == name => note.clone(),
        _ => None,
    })
}

/// Stamp the log as a frame would, then assert that the newest entry's cost
/// holds the stages it named.
///
/// The inequality is what says the row was timed from the work rather than
/// from the write: every phase ran inside the operation, so an entry whose
/// clock started only once the operation was over could not contain them.
pub(crate) fn assert_timed_from_the_work(log: &mut ActionLog) {
    log.settle(std::time::Instant::now(), Vec::new());
    let entry = log.entries().next_back().expect("an entry to settle");
    let took = entry.took.expect("the settle to have stamped it");
    let named: std::time::Duration = entry
        .detail
        .iter()
        .filter_map(|row| match row {
            Detail::Phase { depth: 0, took, .. } => Some(*took),
            _ => None,
        })
        .sum();
    assert!(
        took >= named,
        "the entry reports {took:?}, less than the {named:?} its own stages cost: \
         it was timed from the write rather than from the work",
    );
}

/// A non-zero intrinsic adjustment of the size a phone camera's images show:
/// a focal one percent longer, and a principal point moved by two percent of
/// the short side right and one percent up.
pub(crate) const ADJUSTMENT: sfmtool_core::IntrinsicAdjustment =
    sfmtool_core::IntrinsicAdjustment {
        focal: 0.01,
        principal_point: [0.02, -0.01],
        radial_bspline: [0.0; 2],
        rolling_shutter: [0.0; 3],
    };

/// `recon` with `adjustment` on image `image`, and the image's camera listing
/// both parameters as varying per image.
pub(crate) fn with_adjustment(
    mut recon: sfmtool_core::SfmrReconstruction,
    image: usize,
    adjustment: sfmtool_core::IntrinsicAdjustment,
) -> sfmtool_core::SfmrReconstruction {
    let image_set = &mut recon.image_set;
    let camera = image_set.images[image].camera_index as usize;
    image_set.images[image].intrinsic_adjustment = adjustment;
    image_set
        .per_image_adjustments
        .resize(image_set.cameras.len(), Default::default());
    image_set.per_image_adjustments[camera] = sfmtool_core::reconstruction::PerImageAdjustments {
        focal: true,
        principal_point: true,
        radial_bspline: false,
        rolling_shutter: false,
        rolling_shutter_scanlines: None,
    };
    recon
}

/// Per-image lens corrections about ten times the size the one measured phone
/// capture shows, so that what they move is well clear of rounding: a radial
/// correction of two percent of the normalized radius at the spline's domain
/// end, and rolling-shutter rates of tens of milliradians per short side.
pub(crate) const LENS_CORRECTIONS: sfmtool_core::IntrinsicAdjustment =
    sfmtool_core::IntrinsicAdjustment {
        focal: 0.0,
        principal_point: [0.0; 2],
        radial_bspline: [0.01, 0.02],
        rolling_shutter: [0.02, -0.01, 0.005],
    };

/// `recon` with every camera made `SFMTOOL_PINHOLE`, the camera's focal and
/// principal point kept and a spline of four zero coefficients on `[0, 1.2]`,
/// so it projects as the pinhole did but can take a radial correction and
/// rolling-shutter rates.
pub(crate) fn as_sfmtool_pinhole(
    mut recon: sfmtool_core::SfmrReconstruction,
) -> sfmtool_core::SfmrReconstruction {
    for camera in &mut recon.image_set.cameras {
        let (focal_length, _) = camera.focal_lengths();
        let (principal_point_x, principal_point_y) = camera.principal_point();
        camera.model = sfmtool_core::CameraModel::SfmtoolPinhole {
            focal_length,
            principal_point_x,
            principal_point_y,
            bspline_rho_max: 1.2,
            bspline: vec![0.0; 4],
        };
    }
    recon
}

/// `recon` with `adjustment` on image `image`, the image's camera listing all
/// four parameters as varying per image, with the scanlines setting
/// `scanlines`.
pub(crate) fn with_lens_corrections(
    recon: sfmtool_core::SfmrReconstruction,
    image: usize,
    adjustment: sfmtool_core::IntrinsicAdjustment,
    scanlines: sfmtool_core::camera::RollingShutterScanlines,
) -> sfmtool_core::SfmrReconstruction {
    let mut recon = with_adjustment(recon, image, adjustment);
    let camera = recon.image_set.images[image].camera_index as usize;
    let varies = &mut recon.image_set.per_image_adjustments[camera];
    varies.radial_bspline = true;
    varies.rolling_shutter = true;
    varies.rolling_shutter_scanlines = Some(scanlines);
    recon
        .image_set
        .check_image_intrinsics()
        .expect("the corrections apply to the camera");
    recon
}

/// `recon` with image `image` moved onto a camera entry of its own that holds
/// the image's intrinsics, its adjustment applied, and with no adjustment.
///
/// What an adjusted image has to draw exactly as: the same photograph through
/// the same intrinsics, said the old way.
pub(crate) fn image_on_own_camera(
    recon: &sfmtool_core::SfmrReconstruction,
    image: usize,
) -> sfmtool_core::SfmrReconstruction {
    let mut out = recon.clone();
    let intrinsics = recon.image_set.image_intrinsics(image).into_owned();
    let image_set = &mut out.image_set;
    image_set.cameras.push(intrinsics);
    if !image_set.per_image_adjustments.is_empty() {
        image_set
            .per_image_adjustments
            .resize(image_set.cameras.len(), Default::default());
    }
    image_set.images[image].camera_index = (image_set.cameras.len() - 1) as u32;
    image_set.images[image].intrinsic_adjustment = Default::default();
    out.metadata.camera_count = image_set.cameras.len() as u32;
    out
}

/// `job` with the files `paths` removed as its `render` phase starts, after
/// its read phase has decoded them; with a photograph cache whose budget is
/// smaller than one photograph, a render then needs a photograph whose tiles
/// were evicted and whose file is gone.
pub(crate) fn removing_on_render(
    job: crate::background::Job,
    paths: Vec<std::path::PathBuf>,
) -> crate::background::Job {
    Box::new(move |progress| {
        let remove = |event: sfmtool_core::progress::Event<'_>| {
            if let sfmtool_core::progress::Event::Enter {
                phase: "render", ..
            } = event
            {
                for path in &paths {
                    let _ = std::fs::remove_file(path);
                }
            }
            progress.forward(event);
        };
        job(&progress.tapped(&remove))
    })
}

/// A photograph cache that keeps the tiles of only the photograph it decoded
/// last.
pub(crate) fn one_photograph_cache() -> std::sync::Arc<sfmtool_core::camera::PhotographCache> {
    std::sync::Arc::new(sfmtool_core::camera::PhotographCache::new(
        sfmtool_core::camera::PhotographCacheOptions {
            budget_bytes: 1,
            ..Default::default()
        },
    ))
}

/// Every pixel of level 0 of `photograph`, read from its tiles.
pub(crate) fn level_0_pixels(photograph: &sfmtool_core::camera::TiledPhotograph) -> Vec<u8> {
    let (x1, y1) = photograph.layout().level_size(0);
    let rect = sfmtool_core::camera::sampler::LevelRect {
        x0: 0,
        y0: 0,
        x1,
        y1,
    };
    let pool = sfmtool_core::camera::sampler::RegionPool::with_capacity(u64::MAX);
    let read = sfmtool_core::camera::sampler::read_source_rect(
        photograph,
        &pool,
        0,
        rect,
        &Progress::none(),
    )
    .expect("a photograph holding every tile");
    read.image().data().to_vec()
}

/// `recon` without its inline keypoints: the value an open gives for a version
/// 16 `sift_files` file written without `tracks/keypoints_xy` whose `.sift`
/// files cannot be read, which states no pixel for any observation.
pub(crate) fn without_inline_keypoints(
    mut recon: sfmtool_core::SfmrReconstruction,
) -> sfmtool_core::SfmrReconstruction {
    if let sfmtool_core::ObservationSource::SiftFiles { .. } = &recon.point_set.observations {
        recon.point_set.keypoints_xy = None;
    }
    recon
}

/// Set `recon`'s `sift_content_hashes` to the hashes of the `.sift` files on
/// disk, so that it is a reconstruction built from them. An image with no file
/// keeps its entry.
pub(crate) fn record_sift_content_hashes(recon: &mut sfmtool_core::SfmrReconstruction) {
    for image in 0..recon.image_count() {
        let path = recon.sift_path_for_image(image).unwrap();
        let Ok((_, _, stored)) = sfmtool_sift_format::read_sift_metadata(&path) else {
            continue;
        };
        if let sfmtool_core::ObservationSource::SiftFiles {
            sift_content_hashes,
            ..
        } = &mut recon.point_set.observations
        {
            sift_content_hashes[image] =
                sfmtool_archive_io::parse_hash_bytes(&stored.content_xxh128).unwrap();
        }
    }
}

/// Rewrite the current-version `sift_files` `.sfmr` at `path` in place as a
/// version 16 file written without `tracks/keypoints_xy`, which version 16
/// allowed: the entry left out, `has_keypoints_xy` false, no patch surface
/// keys in `points3d/metadata.json`, no `colour_model/` section or hash key
/// and `metadata.json` at version 16. The
/// readers do not check the content hashes, so they are left as they are.
pub(crate) fn rewrite_as_version_16_without_keypoints(path: &std::path::Path) {
    use std::io::{Read, Write};

    let mut archive = zip::ZipArchive::new(std::fs::File::open(path).unwrap()).unwrap();
    let mut entries = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).unwrap();
        let name = entry.name().unwrap().to_string();
        let mut compressed = Vec::new();
        entry.read_to_end(&mut compressed).unwrap();
        entries.push((name, compressed));
    }
    drop(archive);
    let edit_json = |compressed: &[u8], key: &str, value: serde_json::Value| {
        let raw = zstd::stream::decode_all(compressed).unwrap();
        let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        json[key] = value;
        zstd::bulk::compress(&serde_json::to_vec(&json).unwrap(), 3).unwrap()
    };
    let mut zip = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, compressed) in entries {
        let bytes = match name.as_str() {
            n if n.starts_with("tracks/keypoints_xy.") => continue,
            // The colour model, which no version before 19 defines.
            n if n.starts_with("colour_model/") => continue,
            "content_hash.json.zst" => {
                let raw = zstd::stream::decode_all(&compressed[..]).unwrap();
                let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
                json.as_object_mut().unwrap().remove("colour_model_xxh128");
                zstd::bulk::compress(&serde_json::to_vec(&json).unwrap(), 3).unwrap()
            }
            "metadata.json.zst" => edit_json(&compressed, "version", serde_json::json!(16)),
            "tracks/metadata.json.zst" => {
                edit_json(&compressed, "has_keypoints_xy", serde_json::json!(false))
            }
            // The patch surface keys, which version 16 does not define.
            "points3d/metadata.json.zst" => {
                let raw = zstd::stream::decode_all(&compressed[..]).unwrap();
                let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
                let keys = json.as_object_mut().unwrap();
                keys.remove("has_patch_surface");
                keys.remove("patch_surface_resolution");
                zstd::bulk::compress(&serde_json::to_vec(&json).unwrap(), 3).unwrap()
            }
            _ => compressed,
        };
        zip.start_file(&name, stored).unwrap();
        zip.write_all(&bytes).unwrap();
    }
    zip.finish().unwrap();
}

/// A photograph held in a photograph cache of its own, as a panel test hands
/// it to Image Detail: the cache answers its layout and its tiles at once,
/// cut from `image`, so a frame draws it as the panel draws a photograph
/// the session's cache holds, and starts no task.
pub(crate) struct HeldPhotograph {
    cache: std::sync::Arc<sfmtool_core::camera::PhotographCache>,
    requests: crate::state::PhotographRequests,
    path: std::path::PathBuf,
}

impl HeldPhotograph {
    pub(crate) fn new(image: &sfmtool_core::camera::image::ImageU8) -> Self {
        let cache = sfmtool_core::camera::PhotographCache::new(
            sfmtool_core::camera::PhotographCacheOptions {
                budget_bytes: 1 << 30,
                ..Default::default()
            },
        );
        let path = std::path::PathBuf::from("/held/photograph.jpg");
        let copy = sfmtool_core::camera::image::ImageU8::new(
            image.width(),
            image.height(),
            image.channels(),
            image.data().to_vec(),
        )
        .unwrap();
        cache.insert(&path, copy);
        Self {
            cache: std::sync::Arc::new(cache),
            requests: crate::state::PhotographRequests::default(),
            path,
        }
    }

    /// A photograph the cache does not hold and knows nothing of, whose reads
    /// wait in a queue that is never run: what the panel sees of a
    /// photograph the cache has dropped, until it is read again.
    pub(crate) fn dropped() -> Self {
        let cache = sfmtool_core::camera::PhotographCache::new(
            sfmtool_core::camera::PhotographCacheOptions {
                budget_bytes: 1 << 30,
                ..Default::default()
            },
        );
        Self {
            cache: std::sync::Arc::new(cache),
            requests: crate::state::PhotographRequests::queued().0,
            path: std::path::PathBuf::from("/held/photograph.jpg"),
        }
    }

    /// The photograph as the panel asks for it.
    pub(crate) fn source(&self) -> crate::state::PhotographSource<'_> {
        crate::state::PhotographSource {
            cache: &self.cache,
            requests: &self.requests,
            path: &self.path,
        }
    }
}

/// The demo scene at its default options, rendered once for the whole test
/// binary, and the exact reconstruction of it: five 640 x 480 photographs of
/// a textured ground and a cube, and an `embedded_patches` value whose every
/// keypoint is its point's projection and every normal its surface's
/// (`specs/drafts/demo-scene.md`).
///
/// For a test whose assertion needs photographs that agree with the value:
/// a photometric step whose answer can be checked against the stored truth.
/// A test that only wants a cheap value with no pixels keeps
/// `SfmrReconstruction::demo` or `projected_embedded_demo`.
pub(crate) struct DemoSceneFixture {
    pub(crate) scene: sfmtool_core::reconstruction::DemoScene,
    pub(crate) recon: sfmtool_core::SfmrReconstruction,
}

/// The one [`DemoSceneFixture`] of the test binary. The render and the value
/// take about a tenth of a second, paid by the first test that asks.
pub(crate) fn demo_scene() -> &'static DemoSceneFixture {
    static SCENE: std::sync::OnceLock<DemoSceneFixture> = std::sync::OnceLock::new();
    SCENE.get_or_init(|| {
        use sfmtool_core::progress::Progress;
        use sfmtool_core::reconstruction::{DemoScene, DemoSceneOptions};
        let scene = DemoScene::render(&DemoSceneOptions::default(), &Progress::none())
            .expect("the default scene renders");
        let recon = scene
            .reconstruction(&Progress::none())
            .expect("the default scene's value builds");
        DemoSceneFixture { scene, recon }
    })
}

/// A state holding `recon`, a value of the demo scene's images, as its one
/// node, with each of the scene's photographs in the photograph cache as the
/// photograph of its image, so a step that reads pixels finds them without a
/// file on disk.
pub(crate) fn demo_scene_state_of(
    recon: sfmtool_core::SfmrReconstruction,
) -> (crate::state::AppState, crate::scene::ReconId) {
    let mut state = crate::state::AppState::new();
    state.append_node(crate::scene::SceneNode::demo(recon));
    let id = state.selected_recon.expect("a selected reconstruction");
    for (index, photograph) in demo_scene().scene.photographs().iter().enumerate() {
        let copy = sfmtool_core::camera::image::ImageU8::new(
            photograph.width(),
            photograph.height(),
            photograph.channels(),
            photograph.data().to_vec(),
        )
        .unwrap();
        state.insert_photograph(id, index, copy);
    }
    (state, id)
}

/// The index of the first point of the demo scene's value whose stored normal
/// is `normal` and which `views` cameras observe.
pub(crate) fn demo_scene_point(normal: [f32; 3], views: usize) -> usize {
    let recon = &demo_scene().recon;
    (0..recon.point_count())
        .find(|&p| {
            let n = recon.point_set.points[p].normal;
            (n - nalgebra::Vector3::from(normal)).norm() < 1e-6
                && recon.point_set.track_image_indices(p).unwrap().len() == views
        })
        .unwrap_or_else(|| panic!("the scene has a point facing {normal:?} seen {views} times"))
}

/// The point [`framed`] leaves without a patch frame.
pub(crate) const FRAMELESS_POINT: usize = 2;

/// The demo reconstruction of `points` points with a patch frame on every
/// point but [`FRAMELESS_POINT`], whose half-vectors are zero: what
/// *Save Patch...* and `save_point_patch` need, and one point they refuse.
pub(crate) fn framed(points: usize) -> sfmtool_core::SfmrReconstruction {
    let mut recon = sfmtool_core::SfmrReconstruction::demo(points);
    let n = recon.point_count();
    let frame = |axis: usize| {
        ndarray::Array2::<f32>::from_shape_fn((n, 3), |(p, c)| {
            if p == FRAMELESS_POINT || c != axis {
                0.0
            } else {
                0.05
            }
        })
    };
    recon.point_set.patch_u_halfvec_xyz = Some(frame(0));
    recon.point_set.patch_v_halfvec_xyz = Some(frame(1));
    recon.rebuild_derived_fields();
    recon
}

/// One widget of a frame that has a name, as the accessibility tree carries
/// it.
#[derive(Debug, Clone)]
pub(crate) struct NamedWidget {
    pub(crate) name: String,
    pub(crate) role: egui::accesskit::Role,
    /// Where it was laid out, clipped or not.
    pub(crate) rect: egui::Rect,
    pub(crate) enabled: bool,
    pub(crate) id: egui::accesskit::NodeId,
}

/// A form drawn headless in one place frame after frame, whose controls a test
/// finds by name and presses as a person does.
pub(crate) struct FormDriver {
    pub(crate) ctx: egui::Context,
    pub(crate) size: egui::Vec2,
    /// The widgets the last frame drew.
    pub(crate) widgets: Vec<NamedWidget>,
    /// The texts the last frame painted.
    pub(crate) texts: Vec<String>,
}

impl FormDriver {
    /// A screen of `size` points, with tooltips at once and no animation.
    pub(crate) fn new(size: egui::Vec2) -> Self {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        ctx.all_styles_mut(|style| {
            style.interaction.tooltip_delay = 0.0;
            style.interaction.show_tooltips_only_when_still = false;
            style.animation_time = 0.0;
        });
        Self {
            ctx,
            size,
            widgets: Vec::new(),
            texts: Vec::new(),
        }
    }

    /// One frame with `events` delivered.
    pub(crate) fn frame(&mut self, events: Vec<egui::Event>, draw: &mut dyn FnMut(&mut egui::Ui)) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, self.size)),
            events,
            ..Default::default()
        };
        let mut output = self.ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, &mut *draw);
        });
        output.textures_delta.clear();
        self.texts = output_texts(&output);
        let update = output.platform_output.accesskit_update;
        let nodes = update.expect("AccessKit is on").nodes;
        let own = |node: &egui::accesskit::Node| {
            let own = node.label().or(node.value());
            own.filter(|name| !name.is_empty()).map(str::to_string)
        };
        let named = |node: &egui::accesskit::Node| {
            node.label().map(str::to_string).or_else(|| {
                let by = node.labelled_by().first()?;
                let (_, label) = nodes.iter().find(|(id, _)| id == by)?;
                own(label)
            })
        };
        self.widgets = nodes
            .iter()
            .filter_map(|(id, node)| {
                let bounds = node.bounds()?;
                Some(NamedWidget {
                    name: named(node).or_else(|| own(node)).unwrap_or_default(),
                    role: node.role(),
                    rect: egui::Rect::from_min_max(
                        egui::pos2(bounds.x0 as f32, bounds.y0 as f32),
                        egui::pos2(bounds.x1 as f32, bounds.y1 as f32),
                    ),
                    enabled: !node.is_disabled(),
                    id: *id,
                })
            })
            .collect();
    }

    /// The widgets of `role` named `name` in the last frame.
    pub(crate) fn all(&self, role: egui::accesskit::Role, name: &str) -> Vec<NamedWidget> {
        self.widgets
            .iter()
            .filter(|widget| widget.role == role && widget.name == name)
            .cloned()
            .collect()
    }

    /// The one widget of `role` named `name` in the last frame.
    #[track_caller]
    pub(crate) fn the(&self, role: egui::accesskit::Role, name: &str) -> NamedWidget {
        let found = self.all(role, name);
        assert_eq!(found.len(), 1, "{role:?} {name:?} in {:#?}", self.widgets);
        found.into_iter().next().expect("one")
    }

    /// Presses and releases the mouse at `pos`, then settles.
    pub(crate) fn click_at(&mut self, pos: egui::Pos2, draw: &mut dyn FnMut(&mut egui::Ui)) {
        let button = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        self.frame(vec![egui::Event::PointerMoved(pos)], draw);
        self.frame(vec![button(true)], draw);
        self.frame(vec![button(false)], draw);
        // The pointer leaves, so that no tooltip covers what is read next.
        self.frame(vec![egui::Event::PointerGone], draw);
        self.frame(Vec::new(), draw);
    }

    /// Presses the mouse at `from`, moves it right by `step` points in each of
    /// `steps` frames, and releases it, then settles.
    pub(crate) fn drag(
        &mut self,
        from: egui::Pos2,
        step: f32,
        steps: usize,
        draw: &mut dyn FnMut(&mut egui::Ui),
    ) {
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let mut pos = from;
        self.frame(vec![egui::Event::PointerMoved(pos)], draw);
        self.frame(vec![button(pos, true)], draw);
        for _ in 0..steps {
            pos.x += step;
            self.frame(vec![egui::Event::PointerMoved(pos)], draw);
        }
        self.frame(vec![button(pos, false)], draw);
        self.frame(vec![egui::Event::PointerGone], draw);
        self.frame(Vec::new(), draw);
    }

    /// Clicks the one widget of `role` named `name`.
    #[track_caller]
    pub(crate) fn click(
        &mut self,
        role: egui::accesskit::Role,
        name: &str,
        draw: &mut dyn FnMut(&mut egui::Ui),
    ) {
        let pos = self.the(role, name).rect.center();
        self.click_at(pos, draw);
    }

    /// Presses `key`, then settles.
    pub(crate) fn press(&mut self, key: egui::Key, draw: &mut dyn FnMut(&mut egui::Ui)) {
        let event = egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        self.frame(vec![event], draw);
        self.frame(Vec::new(), draw);
    }

    /// Clicks the number box named `name`, which selects what it shows, types
    /// `text` over it and presses Enter.
    #[track_caller]
    pub(crate) fn type_number(
        &mut self,
        name: &str,
        text: &str,
        draw: &mut dyn FnMut(&mut egui::Ui),
    ) {
        self.click(egui::accesskit::Role::SpinButton, name, draw);
        self.frame(vec![egui::Event::Text(text.to_string())], draw);
        self.press(egui::Key::Enter, draw);
    }

    /// Whether the last frame painted a text that holds `part`.
    pub(crate) fn paints(&self, part: &str) -> bool {
        self.texts.iter().any(|text| text.contains(part))
    }
}
