// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! [`AppState`]'s edits: the operations that give a node a new version, and the
//! three that move its cursor -- undo, redo, and the Edit History panel's jump,
//! which is the two of them repeated.
//!
//! See `specs/gui/document-model.md` and `specs/gui/edit-history.md`. Each edit
//! is a function from the value at the node's cursor to the next value, pushed
//! onto that node's history with the map that says what it did to point
//! indexes. Nothing here mutates a reconstruction in place: a point edit writes
//! the *overlay* the new version owns, and a bulk edit builds a whole new base
//! out of the old one.
//!
//! They are here together because two of them are the two shapes every other
//! one follows:
//!
//! - [`AppState::delete_selected_point`] is the **point edit**. It calls
//!   `EditedReconstruction::delete_point` on a clone of the current value, so
//!   the base is the same `Arc` and nothing but the deleted set changed.
//! - [`AppState::delete_image`] is the **bulk edit**. It materialises the
//!   current value when the overlay is not empty, runs
//!   `SfmrReconstruction::subset_by_image_indices` over it, and the output is
//!   the next version's base with an empty overlay, under the row map
//!   `RowMap::by_scan` reads off that call's input and output.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use sfmtool_core::bench::ImageDeletion;
use sfmtool_core::camera::image::{Gamma, ImageU8};
use sfmtool_core::camera::{
    CameraIntrinsics, PhotographCache, PhotographReadError, TiledPhotograph,
};
use sfmtool_core::geometry::RigidTransform;
use sfmtool_core::patch::cloud::{PatchExtent, PatchNormal, ViewReduce};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::progress::Cancelled;
use sfmtool_core::progress_note;
use sfmtool_core::readable::Readable;
use sfmtool_core::reconstruction::prune_covered::{
    prune_covered_observations, PruneCoveredError, PruneCoveredOptions, PruneCoveredReport,
};
use sfmtool_core::reconstruction::triangulation::{
    retriangulate_points, PointVerdict, RetriangulateOptions, RetriangulateReport,
    RetriangulateWhich,
};
use sfmtool_core::{EditedReconstruction, RowMap, SfmrReconstruction};

use crate::action_log::{version_step_text, Kind};
use crate::background::{Finished, Job, Operation, Retriangulated};
use crate::document::{PointMap, VersionSerial};
use crate::progress::Collector;
use crate::scene::{ImageRef, PointRef, ReconId};

use super::{AppState, NOT_LOADED};

/// The patch-frame normal the viewer's `sift_files` → `embedded_patches`
/// conversion seeds each point with: the mean of its point-to-camera
/// directions, which is `sfm xform --to-embedded-patches`'s own default and the
/// only seed that needs nothing but the solve.
const CONVERSION_NORMAL: PatchNormal = PatchNormal::MeanViewing;

/// The half-extent policy that conversion sizes each patch by, and the CLI's
/// own default: `7.5 ×` the median projected keypoint scale across the point's
/// views, so the full patch edge is 15 times the feature. `PatchExtent`'s
/// `Default` *is* that pair, and it is spelled out here rather than taken from
/// `Default` so the two layers are one written-down number rather than two that
/// happen to agree.
const CONVERSION_EXTENT: PatchExtent = PatchExtent::FeatureSize {
    factor: 7.5,
    across: ViewReduce::Median,
};

/// Why `node` cannot be converted to `embedded_patches`, or `None` when it can.
///
/// A free function over the node and the busy sentence rather than a method,
/// because the two callers reach it from different sides: the Scene tree's menu
/// is drawn inside a walk that holds the node and has already given up its
/// borrow of the state, and [`AppState::convert_to_embedded_patches_refusal`]
/// holds the state and looks the node up. One definition, so the greyed entry's
/// hover text and the refusal a call gets are the same sentence.
///
/// `busy` is [`AppState::busy_refusal`]'s answer for this node, and it comes
/// first: an operation already running on the node is the reason that will
/// still be true a moment later.
pub(crate) fn convert_refusal(
    node: &crate::scene::SceneNode,
    busy: Option<&str>,
) -> Option<String> {
    if let Some(why) = busy {
        return Some(why.to_string());
    }
    // The observation source, not `SceneNode::has_patch_data`: that answers
    // whether the node carries reference *bitmaps* to texture its surfels
    // with; this conversion may produce them when photographs are available.
    node.recon().point_set.feature_indexes().is_none().then(|| {
        format!(
            "{} is already an embedded_patches reconstruction.",
            node.label
        )
    })
}

/// Why `node` cannot be retriangulated, or `None` when it can.
///
/// The two reasons a caller can see without solving anything, and they are the
/// core operation's own refusals
/// ([`RetriangulateError`](sfmtool_core::reconstruction::triangulation::RetriangulateError))
/// asked before the gesture rather than after it: the observations carry no
/// pixel to cast a ray through, and no image carries a pose. How many cameras
/// the posed images are taken through is not a reason: each observation is
/// solved through its own image's camera.
///
/// A free function over the node and the busy sentence for the reason
/// [`convert_refusal`] is one: the Scene tree's menu is drawn inside a walk
/// that has already given up its borrow of the state, and the edits look the
/// node up. One definition, so the greyed entry's hover text and the refusal a
/// call gets are the same sentence.
///
/// `busy` is [`AppState::busy_refusal`]'s answer for this node, and it comes
/// first: an operation already running on the node is the reason that will
/// still be true a moment later.
pub(crate) fn retriangulate_refusal(
    node: &crate::scene::SceneNode,
    busy: Option<&str>,
) -> Option<String> {
    if let Some(why) = busy {
        return Some(why.to_string());
    }
    let edited = node.history.current();
    if !edited.has_keypoints() {
        return Some(
            "This reconstruction's observations are .sift feature indexes with no inline \
             keypoints, and retriangulation needs a pixel per observation."
                .to_string(),
        );
    }
    (edited.posed_lens_count() == 0)
        .then(|| "No image of this reconstruction carries a pose.".to_string())
}

/// The Action Log's focal clause for one adjustment: each released camera's
/// focal before and after, and nothing when no focal was released.
///
/// A solve over one camera reads `, focal 2803.5 → 2794.1`, and one over
/// several names each camera by its index, `, camera 0 focal 2803.5 →
/// 2794.1, camera 1 focal 1401.2 → 1399.8`, because a bare list of numbers
/// would not say which lens moved.
fn focal_changes(cameras: &[sfmtool_core::CameraAdjustment]) -> String {
    let released: Vec<&sfmtool_core::CameraAdjustment> =
        cameras.iter().filter(|c| c.focal_released).collect();
    match released.as_slice() {
        [] => String::new(),
        [one] if cameras.len() == 1 => {
            format!(", focal {:.1} → {:.1}", one.focal_before, one.focal_after)
        }
        several => several
            .iter()
            .map(|c| {
                format!(
                    ", camera {} focal {:.1} → {:.1}",
                    c.camera, c.focal_before, c.focal_after
                )
            })
            .collect(),
    }
}

/// The Action Log's principal-point clause for one adjustment: each released
/// camera's principal point before and after, and nothing when no principal
/// point was released.
///
/// A solve over one camera reads `, principal point (1020.0, 768.0) →
/// (1013.1, 787.2)`, and one over several names each camera by its index,
/// `, camera 0 principal point (1020.0, 768.0) → (1013.1, 787.2)`, as the
/// focal's clause does.
fn principal_point_changes(cameras: &[sfmtool_core::CameraAdjustment]) -> String {
    let point = |[x, y]: [f64; 2]| format!("({x:.1}, {y:.1})");
    let released: Vec<&sfmtool_core::CameraAdjustment> = cameras
        .iter()
        .filter(|c| c.principal_point_released)
        .collect();
    match released.as_slice() {
        [] => String::new(),
        [one] if cameras.len() == 1 => format!(
            ", principal point {} → {}",
            point(one.principal_point_before),
            point(one.principal_point_after)
        ),
        several => several
            .iter()
            .map(|c| {
                format!(
                    ", camera {} principal point {} → {}",
                    c.camera,
                    point(c.principal_point_before),
                    point(c.principal_point_after)
                )
            })
            .collect(),
    }
}

/// The Action Log's clause for the per-image releases: for each camera that
/// released a per-image parameter, the widths of the prior its final round ran
/// under, whether they were derived or fixed, and how many of its images ended
/// more than two widths from the camera's mean; nothing when no camera
/// released one.
///
/// A solve over one camera reads `, per-image widths focal 0.42 %, principal
/// point 1.31 % of the short side (20.1 px), derived, 2 images beyond two
/// widths`, naming only the parameters released per image; one over several
/// names each camera by its index, `, camera 1 per-image widths …`. The radial
/// correction's width is in units of the radius over the focal, which is a
/// fraction of the focal, `radial distortion 0.00120 of the focal (1.7 px)`,
/// and the rolling-shutter rates' in radians per short side of readout,
/// `rolling shutter 0.00200 rad per short side`. `short_side` and `focal` are
/// each camera's short side and focal in pixels, by camera index.
fn image_prior_clause(
    cameras: &[sfmtool_core::CameraAdjustment],
    short_side: impl Fn(usize) -> f64,
    focal: impl Fn(usize) -> f64,
) -> String {
    let one = cameras.len() == 1;
    cameras
        .iter()
        .filter_map(|c| {
            let spread = c.image_adjustments.as_ref()?;
            let mut parts = Vec::new();
            if c.image_focal_released {
                parts.push(format!("focal {:.2} %", 100.0 * spread.prior.focal));
            }
            if c.image_radial_bspline_released {
                let width = spread.prior.radial_bspline;
                parts.push(format!(
                    "radial distortion {width:.5} of the focal ({:.1} px)",
                    width * focal(c.camera)
                ));
            }
            if c.image_principal_point_released {
                let width = spread.prior.principal_point;
                parts.push(format!(
                    "principal point {:.2} % of the short side ({:.1} px)",
                    100.0 * width,
                    width * short_side(c.camera)
                ));
            }
            if c.image_rolling_shutter_released {
                parts.push(format!(
                    "rolling shutter {:.5} rad per short side",
                    spread.prior.rolling_shutter
                ));
            }
            let how = if spread.prior_derived {
                "derived"
            } else {
                "fixed"
            };
            let beyond: std::collections::BTreeSet<usize> =
                spread.near_prior.iter().map(|n| n.image).collect();
            let beyond = match beyond.len() {
                0 => String::new(),
                1 => ", 1 image beyond two widths".to_string(),
                n => format!(", {n} images beyond two widths"),
            };
            let camera = if one {
                String::new()
            } else {
                format!("camera {} ", c.camera)
            };
            Some(format!(
                ", {camera}per-image widths {}, {how}{beyond}",
                parts.join(", ")
            ))
        })
        .collect()
}

/// The Action Log's clause for the rolling-shutter scanlines: for each camera
/// that released its images' rolling-shutter rates, the scanlines they were
/// solved on, and where the scanlines were not known, the race that chose
/// them; nothing when no camera released the rates.
///
/// A camera whose scanlines were given or stored reads `, rolling shutter on
/// rows`. One whose scanlines were raced to the end reads `, rolling shutter
/// on rows chosen: cost 49350.0 with rows, 52349.0 with columns over 24931
/// observations, both solves run to the end`, and one whose trailing solve was
/// stopped early reads `, rolling shutter on rows chosen: columns stopped at
/// round 1, iteration 12: cost 16552.7 with rows, 17506.1 with columns (gap
/// 953.4 over 24918 observations)`, the two costs at the pair the stop was
/// decided at, which compare with each other; the winner's cost at the end of
/// its schedule, in its own units, is the report's and not the clause's. One
/// over several cameras names each camera by its index, `, camera 1 rolling
/// shutter on columns`.
fn scanlines_clause(cameras: &[sfmtool_core::CameraAdjustment]) -> String {
    let one = cameras.len() == 1;
    cameras
        .iter()
        .filter(|c| c.image_rolling_shutter_released)
        .filter_map(|c| {
            let setting = scanlines_word(c.rolling_shutter_scanlines?);
            let camera = if one {
                String::new()
            } else {
                format!("camera {} ", c.camera)
            };
            let race = c
                .scanlines_race
                .map_or(String::new(), |race| match race.stop {
                    None => format!(
                        " chosen: cost {:.1} with rows, {:.1} with columns over {} observations, \
                         both solves run to the end",
                        race.rows_cost, race.columns_cost, race.observations
                    ),
                    Some(stop) => format!(
                        " chosen: {} stopped at round {}, iteration {}: cost {:.1} with rows, \
                         {:.1} with columns (gap {:.1} over {} observations)",
                        scanlines_word(stop.stopped),
                        stop.round,
                        stop.iteration,
                        race.rows_cost,
                        race.columns_cost,
                        stop.gap,
                        race.observations
                    ),
                });
            Some(format!(", {camera}rolling shutter on {setting}{race}"))
        })
        .collect()
}

/// A scanlines setting in prose: `rows` or `columns`.
fn scanlines_word(setting: sfmtool_core::camera::RollingShutterScanlines) -> &'static str {
    match setting {
        sfmtool_core::camera::RollingShutterScanlines::Rows => "rows",
        sfmtool_core::camera::RollingShutterScanlines::Columns => "columns",
    }
}

/// The Action Log entry's free-point clause: what the storage decision did.
///
/// `, free points decided at 0.412 px: 3 to finite, 25 to directions`, with `
/// before the final round converged` appended when it stopped on its iteration
/// budget or settled with a distortion held at its step guard, since a level
/// read from such a round still carries pose error and errs toward
/// directions, and `, 2 not scored` after the counts when the final round kept
/// too few observations of some free points to score them.
/// `, free points not decided` when there was no level to decide at, and
/// nothing when the adjustment kept every point's representation.
fn free_point_clause(decision: Option<&sfmtool_core::geometry::FreePointDecision>) -> String {
    let Some(d) = decision else {
        return String::new();
    };
    let unconverged = if d.converged {
        ""
    } else {
        " before the final round converged"
    };
    match d.sigma_px.filter(|_| d.decided) {
        Some(sigma) => {
            let unscored = if d.unscored > 0 {
                format!(", {} not scored", d.unscored)
            } else {
                String::new()
            };
            format!(
                ", free points decided at {sigma:.3} px{unconverged}: {} to finite, \
                 {} to directions{unscored}",
                d.to_finite, d.to_direction
            )
        }
        None => ", free points not decided".to_string(),
    }
}

/// The version label's release clause: what the solve released of each
/// camera's lens.
///
/// Nothing when every camera was held, since `Bundle adjusted <node>` alone
/// already says only poses and points moved. A camera's released parts are
/// named in the order focal, principal point, lens distortion: `, focal and
/// principal point released`, `, focal, principal point and lens distortion
/// released`. The parts released per image follow as a phrase of their own,
/// `, focal and principal point released per image`, or after the shared ones,
/// `, lens distortion released, focal released per image`, in the order focal,
/// radial distortion, principal point, rolling shutter: `, focal, radial
/// distortion and rolling shutter released per image`. A part released per
/// image is not named again among the shared ones, though its shared value
/// moves with it. When every camera released the same thing, one phrase: `,
/// focal released` over one camera, and `, focal released on every camera`
/// over several. When the cameras differ, each is named by its index, `,
/// camera 0 focal and lens distortion released, camera 1 held`, because the
/// label is the one line that says which lens moved.
fn release_clause(cameras: &[sfmtool_core::CameraAdjustment]) -> String {
    let list = |parts: &[&str]| match parts {
        [] => String::new(),
        [one] => one.to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    };
    let words = |c: &sfmtool_core::CameraAdjustment| {
        let pick = |pairs: &[(bool, &'static str)]| -> Vec<&'static str> {
            pairs
                .iter()
                .filter_map(|&(released, part)| released.then_some(part))
                .collect()
        };
        let shared = pick(&[
            (c.focal_released && !c.image_focal_released, "focal"),
            (
                c.principal_point_released && !c.image_principal_point_released,
                "principal point",
            ),
            (c.distortion_released, "lens distortion"),
        ]);
        let per_image = pick(&[
            (c.image_focal_released, "focal"),
            (c.image_radial_bspline_released, "radial distortion"),
            (c.image_principal_point_released, "principal point"),
            (c.image_rolling_shutter_released, "rolling shutter"),
        ]);
        match (shared.is_empty(), per_image.is_empty()) {
            (true, true) => "held".to_string(),
            (false, true) => format!("{} released", list(&shared)),
            (true, false) => format!("{} released per image", list(&per_image)),
            (false, false) => format!(
                "{} released, {} released per image",
                list(&shared),
                list(&per_image)
            ),
        }
    };
    let Some(first) = cameras.first().map(words) else {
        return String::new();
    };
    if cameras.iter().all(|c| words(c) == first) {
        return match (first.as_str(), cameras.len()) {
            ("held", _) => String::new(),
            (w, 1) => format!(", {w}"),
            (w, _) => format!(", {w} on every camera"),
        };
    }
    cameras
        .iter()
        .map(|c| format!(", camera {} {}", c.camera, words(c)))
        .collect()
}

/// Why `node`'s covered observations cannot be pruned, or `None` when they can.
///
/// The three reasons a caller can see without reading a single footprint, and
/// they are the core operation's own refusals ([`PruneCoveredError`]) asked
/// before the gesture rather than after it: the points carry no patch frame to
/// read a footprint off, the observations carry no pixel for one to sit at, and
/// no image carries a pose to project through.
///
/// A free function over the node and the busy sentence for the reason
/// [`retriangulate_refusal`] is one, and `busy` comes first for the same reason:
/// an operation already running on the node is the reason that will still be
/// true a moment later.
pub(crate) fn prune_covered_refusal(
    node: &crate::scene::SceneNode,
    busy: Option<&str>,
) -> Option<String> {
    if let Some(why) = busy {
        return Some(why.to_string());
    }
    let edited = node.history.current();
    if !edited.has_patch_frames() {
        return Some(
            "This reconstruction's points carry no patch frame, and an observation's \
             footprint is that frame projected into the image that saw it."
                .to_string(),
        );
    }
    if !edited.has_keypoints() {
        return Some(
            "This reconstruction's observations are .sift feature indexes with no inline \
             keypoints, and a footprint needs a pixel to sit at."
                .to_string(),
        );
    }
    (edited.posed_lens_count() == 0)
        .then(|| "No image of this reconstruction carries a pose.".to_string())
}

/// What one prune did, as the Action Log says it.
fn prune_covered_summary(report: &PruneCoveredReport) -> String {
    if !report.changed {
        return "no effect, no observation is covered by a finer one".to_string();
    }
    let mut text = format!(
        "{} of {} observations retired",
        report.census.rows_removed, report.observations_before
    );
    let dropped = report.points_before - report.points_after;
    if dropped > 0 {
        text.push_str(&format!(", {dropped} points dropped"));
    }
    if report.protected_rows_spared > 0 {
        text.push_str(&format!(
            ", {} pinned rows spared",
            report.protected_rows_spared
        ));
    }
    if report.degenerate_rows > 0 {
        text.push_str(&format!(
            ", {} rows without a usable footprint",
            report.degenerate_rows
        ));
    }
    text
}

/// What deleting an image did to the bench, as a clause the delete's own
/// sentence ends with: empty when no bench observation was in the image, since
/// moving the later ones down by one is bookkeeping a reader need not be told.
fn bench_deletion_text(deletion: &ImageDeletion) -> String {
    let plural = |n: usize, one: &'static str, many: &'static str| if n == 1 { one } else { many };
    let mut parts = Vec::new();
    if deletion.dropped > 0 {
        parts.push(format!(
            "dropped {} bench {} in it",
            deletion.dropped,
            plural(deletion.dropped, "observation", "observations")
        ));
    }
    if deletion.endpoints_cleared > 0 {
        parts.push(format!(
            "cleared {} bench measurement {} in it",
            deletion.endpoints_cleared,
            plural(deletion.endpoints_cleared, "endpoint", "endpoints")
        ));
    }
    if parts.is_empty() {
        return String::new();
    }
    let mut text = format!("; {}", parts.join(" and "));
    let left = match (deletion.dropped > 0, deletion.endpoints_cleared > 0) {
        (true, false) => "no other observations",
        (false, true) => "no other endpoint",
        _ => "nothing in another image",
    };
    if !deletion.discarded.is_empty() {
        text.push_str(&format!(
            " and discarded {}, which had {left}",
            deletion.discarded.join(", ")
        ));
    }
    text
}

/// How many rules [`direction_rule`] names.
const DIRECTION_RULES: usize = 4;

/// Where a rule that turns a point into a direction goes in the whole-value
/// sentence, and the words that name it there; `None` for a verdict that leaves
/// a position, or a direction the caller stated, or says nothing about the
/// point.
///
/// The match names every verdict, so a new one does not compile until it is
/// placed here and the sentence cannot leave a rule out without saying so.
pub(crate) fn direction_rule(verdict: PointVerdict) -> Option<(usize, &'static str)> {
    match verdict {
        PointVerdict::Thin => Some((0, "too thin to place")),
        PointVerdict::NoDepth => Some((1, "with no depth in their rays at the noise level")),
        PointVerdict::Behind => Some((2, "behind a camera that sees them")),
        PointVerdict::OverBar => Some((3, "past the reprojection bar")),
        PointVerdict::Finite
        | PointVerdict::FinitePruned
        | PointVerdict::Marked
        | PointVerdict::Ranged
        | PointVerdict::Few
        | PointVerdict::NoConsensus => None,
    }
}

/// What one retriangulation did, as the Action Log says it.
///
/// The version label is the short half the Edit History panel lists; the
/// sentence is that label plus the numbers, which is the shape every other edit
/// here reports in.
fn retriangulate_summary(report: &RetriangulateReport) -> String {
    let mut text = format!("{} of {} points moved", report.moved(), report.read());
    let crossed = report.crossed();
    if crossed > 0 {
        text.push_str(&format!(", {crossed} crossed to or from infinity"));
    }
    // A constrained point that crossed was written free, as the format
    // releases any point whose representation an edit rewrites.
    let released = report.released();
    if released > 0 {
        text.push_str(&format!(", {released} released from their constraint"));
    }
    // The rules that turned a point into a direction, each named where it
    // took any, so a reader can tell a thin capture from a geometry the
    // cameras disagree with.
    let mut directions = [0usize; DIRECTION_RULES];
    let mut words = [""; DIRECTION_RULES];
    for status in &report.points {
        if let Some((k, w)) = status.outcome.verdict().and_then(direction_rule) {
            directions[k] += 1;
            words[k] = w;
        }
    }
    for (n, words) in directions.iter().zip(words) {
        if *n > 0 {
            text.push_str(&format!(", {n} {words}"));
        }
    }
    let pruned = report.with_verdict(PointVerdict::FinitePruned);
    if pruned > 0 {
        text.push_str(&format!(", {pruned} placed on the observations that agree"));
    }
    let kept = report.kept();
    if kept > 0 {
        text.push_str(&format!(
            ", {kept} left where they were for too few observations"
        ));
    }
    // The consensus fit's two counts, both zero under the fit over every
    // observation: the points no majority agrees on, which keep their
    // geometry, and the observations it found disagreeing, which stay in
    // their tracks.
    let no_consensus = report.with_verdict(PointVerdict::NoConsensus);
    if no_consensus > 0 {
        text.push_str(&format!(
            ", {no_consensus} left where they were with no consensus"
        ));
    }
    if !report.disagreeing.is_empty() {
        text.push_str(&format!(
            ", {}",
            retriangulate_fit::disagreeing_kept(report.disagreeing.len())
        ));
    }
    let held = report.held();
    if held > 0 {
        text.push_str(&format!(", {held} held"));
    }
    let median_shift = report.median_shift();
    if median_shift.is_finite() {
        text.push_str(&format!(", median shift {median_shift:.4}"));
    }
    text
}

/// Decoded images for one edit, owning what a [`ProjectedImage`] borrows: each
/// photograph the cache handed back, as it handed it back.
///
/// One entry per image of the node, because the patch kernels index their view
/// slice by image index; the entries the call does not read are one-pixel
/// placeholders.
pub(crate) struct DecodedViews {
    cameras: Vec<CameraIntrinsics>,
    poses: Vec<RigidTransform>,
    /// The photographs, which the tests compare with the cache's own to show
    /// a photograph was taken from it rather than read again.
    sources: Vec<Arc<TiledPhotograph>>,
    /// Per image, whether its source is its photograph rather than the
    /// placeholder an unused or unreadable image gets.
    present: Vec<bool>,
}

/// Where one photometric step's photographs are to come from, before any of
/// them has been decoded.
///
/// What crosses to a **worker**: the poses and each image's intrinsics (its
/// camera with its intrinsic adjustment applied), which are cheap,
/// per image the path its photograph is read from (or nothing, for an image
/// the step does not read), and the viewer's photograph cache
/// ([`AppState::photographs`]). Building one reads nothing, so it costs the GUI
/// thread a path join per image; the worker asks the cache for every path at
/// once, which hands back what it holds and decodes the rest in parallel, and
/// what the worker decodes stays in the cache for the next step and the
/// panels.
pub(crate) struct ViewSources {
    cameras: Vec<CameraIntrinsics>,
    poses: Vec<RigidTransform>,
    /// Per image, the path to read and the image's name for the refusal, or
    /// `None` for an image the step does not read: a one-pixel placeholder,
    /// which no kernel samples.
    paths: Vec<Option<(PathBuf, String)>>,
    photographs: Arc<PhotographCache>,
}

/// What [`ViewSources::fetch`] found: per image, `None` for an image the step
/// does not read, else what the cache answered for it (`None` inside for a
/// file that cannot be read).
type Fetched = Vec<Option<Option<Arc<TiledPhotograph>>>>;

/// How a step that reads photographs divides its bar between the decode
/// ([`ViewSources::decode`] or [`ViewSources::decode_available`]) and the work
/// that reads them, as weights for
/// [`Progress::split`](sfmtool_core::progress::Progress::split).
///
/// The decode counts its images to the end of the range it is handed, so a
/// step that handed it its whole range would show a full bar before its kernel
/// had begun. Even, because either half can be the longer: a decode the cache
/// answers takes milliseconds, and one that reads every file takes seconds.
pub(crate) const DECODE_AND_STEP: [f32; 2] = [1.0, 1.0];

/// Write the `read regions` phase's note after a step's kernel call: how
/// many region pyramids the call's reads assembled from the photographs'
/// tiles, how many reused the regions a view kept, and how many read through
/// the tiles instead ([`RegionPoolStats`](sfmtool_core::camera::sampler::RegionPoolStats)).
pub(crate) fn note_region_reads(
    progress: &sfmtool_core::progress::Progress<'_>,
    pool: &sfmtool_core::camera::sampler::RegionPool,
) {
    let mut phase = progress.phase("read regions");
    progress_note!(phase, "{}", pool.stats());
}

/// Bytes in a GiB, for the cache occupancy in the `decode images` note and
/// the cluster-patches build's `read photographs` note.
pub(crate) const GIB: f64 = (1u64 << 30) as f64;

/// The out-of-core photographs a `get_many` read from their mip level files
/// and the mipmaps it made, for the `decode images` and `read photographs`
/// notes: `, {f} read from mip level files, {m} mipmaps made`, each part only
/// when it is not 0, so a read of in-core photographs alone adds nothing.
pub(crate) fn mipmap_counts(tally: &sfmtool_core::camera::GetManyTally) -> String {
    let mut counts = String::new();
    if tally.from_mipmaps > 0 {
        counts += &format!(", {} read from mip level files", tally.from_mipmaps);
    }
    if tally.mipmaps_made > 0 {
        counts += &format!(", {} mipmaps made", tally.mipmaps_made);
    }
    counts
}

impl ViewSources {
    /// The images whose photographs this reads, in index order: every image
    /// but the placeholders.
    #[cfg(test)]
    pub(crate) fn read_images(&self) -> Vec<usize> {
        self.paths
            .iter()
            .enumerate()
            .filter(|(_, path)| path.is_some())
            .map(|(i, _)| i)
            .collect()
    }

    /// Ask the cache for every photograph the step reads, inside the
    /// `decode images` phase, and write the phase note: how many were read
    /// from disk, how many the cache already had, how many could not be read
    /// when `with_unreadable`, and how full the cache is afterwards.
    fn fetch(
        &self,
        progress: &sfmtool_core::progress::Progress<'_>,
        with_unreadable: bool,
    ) -> Result<Fetched, Cancelled> {
        let mut phase = progress.phase("decode images");
        let wanted: Vec<&Path> = self
            .paths
            .iter()
            .flatten()
            .map(|(path, _)| path.as_path())
            .collect();
        let (found, tally) = self.photographs.get_many(&wanted, &phase)?;
        let stats = self.photographs.stats();
        let occupancy = format!(
            "cache {:.1} of {:.1} GiB",
            stats.bytes as f64 / GIB,
            stats.budget_bytes as f64 / GIB
        );
        let (read, reused, missing) = (tally.read, tally.reused, tally.unreadable);
        let mipmaps = mipmap_counts(&tally);
        if with_unreadable {
            progress_note!(
                phase,
                "{read} read from disk, {reused} reused from the cache{mipmaps}, {missing} unreadable, {occupancy}"
            );
        } else {
            progress_note!(
                phase,
                "{read} read from disk, {reused} reused from the cache{mipmaps}, {occupancy}"
            );
        }
        let mut found = found.into_iter();
        Ok(self
            .paths
            .iter()
            .map(|path| {
                path.as_ref()
                    .map(|_| found.next().expect("one answer per path"))
            })
            .collect())
    }

    /// Every photograph the step reads, from the cache or decoded into it, and
    /// the one-pixel placeholder for every image it does not read, reporting
    /// through `progress`.
    ///
    /// The refusal a file that cannot be read produces is the caller's own
    /// sentence, arriving from the worker rather than from the gesture: the
    /// step cannot know before it starts which photographs are readable, and a
    /// step that answered that question first would be the wait this type
    /// exists to remove.
    ///
    /// A cancelled `progress` also ends in an `Err`, so a caller checks
    /// [`is_cancelled`](sfmtool_core::progress::Progress::is_cancelled) before
    /// reporting the error as a failure.
    pub(crate) fn decode(
        self,
        progress: &sfmtool_core::progress::Progress<'_>,
    ) -> Result<DecodedViews, String> {
        let fetched = self
            .fetch(progress, false)
            .map_err(|_| "Cancelled.".to_string())?;
        let unreadable = self
            .paths
            .iter()
            .zip(&fetched)
            .find(|(_, found)| matches!(found, Some(None)));
        if let Some((Some((_, name)), _)) = unreadable {
            return Err(format!("Cannot read {name}."));
        }
        Ok(self.into_views(fetched))
    }

    /// [`Self::decode`] for a step that can do without some of its
    /// photographs: one that cannot be read is left out, as an image the step
    /// does not use is, rather than refusing the step. Polls `progress` between
    /// photographs, and hands back [`Cancelled`] when asked to stop.
    pub(crate) fn decode_available(
        self,
        progress: &sfmtool_core::progress::Progress<'_>,
    ) -> Result<DecodedViews, Cancelled> {
        let fetched = self.fetch(progress, true)?;
        Ok(self.into_views(fetched))
    }

    /// The views over what [`Self::fetch`] found, with the placeholder in every
    /// slot that has no photograph.
    fn into_views(self, fetched: Fetched) -> DecodedViews {
        let placeholder = Arc::new(TiledPhotograph::from_image(
            ImageU8::new(1, 1, 3, vec![0u8; 3])
                .expect("the data holds one byte per channel of every pixel"),
            Gamma::SRGB,
        ));
        let (sources, present): (Vec<_>, Vec<_>) = fetched
            .into_iter()
            .map(|found| match found.flatten() {
                Some(source) => (source, true),
                None => (Arc::clone(&placeholder), false),
            })
            .unzip();
        DecodedViews {
            cameras: self.cameras,
            poses: self.poses,
            sources,
            present,
        }
    }
}

impl DecodedViews {
    /// Per image, its photograph, or `None` for an image the step
    /// does not use or could not read: the form a step that tolerates missing
    /// photographs takes.
    pub(crate) fn source_slots(&self) -> Vec<Option<&TiledPhotograph>> {
        self.sources
            .iter()
            .zip(&self.present)
            .map(|(source, &present)| present.then_some(&**source))
            .collect()
    }

    /// Per image, its view, or `None` for an image the step does not read:
    /// the form an operation takes that leaves out an image with no
    /// photograph to hand rather than reading a placeholder.
    pub(crate) fn view_slots(&self) -> Vec<Option<ProjectedImage<'_>>> {
        self.views()
            .into_iter()
            .zip(&self.present)
            .map(|(view, &present)| present.then_some(view))
            .collect()
    }

    /// The borrowed form a patch kernel takes.
    pub(crate) fn views(&self) -> Vec<ProjectedImage<'_>> {
        self.cameras
            .iter()
            .zip(&self.poses)
            .zip(&self.sources)
            .map(|((camera, cam_from_world), source)| ProjectedImage {
                camera,
                cam_from_world,
                source,
            })
            .collect()
    }
}

mod bundle_adjust_passes;
mod colour_model;
mod fill_surface_gaps;
mod inconsistent_colour;
mod patch_surfaces;
mod refine_all_normals;
mod refit_all_points;
mod retriangulate_fit;
mod sort_images;
mod switch_camera_model;

pub(crate) use bundle_adjust_passes::AdjustedPasses;
#[cfg(test)]
pub(crate) use colour_model::tests as colour_model_tests;
pub(crate) use colour_model::{
    calibrate_colour_model_refusal, calibrate_images_not_calibrated_refusal, colour_model_state,
    drop_colour_model_refusal, ColourCalibrationKind,
};
#[cfg(test)]
pub(crate) use fill_surface_gaps::tests::{filled_state, gap_state, mixed_report};
pub(crate) use fill_surface_gaps::{fill_surface_gaps_refusal, FillSurfaceGapsRun};
#[cfg(feature = "mcp")]
pub(crate) use fill_surface_gaps::{refusal_counts, worst_first};
pub(crate) use inconsistent_colour::{
    clear_inconsistent_colour_refusal, CLEAR_INCONSISTENT_COLOUR,
    CLEAR_INCONSISTENT_COLOUR_OPERATION,
};
pub(crate) use patch_surfaces::{drop_patch_surfaces_refusal, to_patch_surfaces_refusal};
pub(crate) use refine_all_normals::{refine_refusal, RefineAllNormalsStep};
pub(crate) use refit_all_points::refit_refusal;
pub(crate) use retriangulate_fit::{
    ConsensusFound, RetriangulateFit, ALL_OBSERVATIONS_LABEL, CONSENSUS_LABEL,
};
pub(crate) use sort_images::{sort_images_refusal, SORT_IMAGES_BY_NAME};

#[cfg(feature = "mcp")]
pub(crate) use switch_camera_model::drop_refusal;
#[cfg(test)]
pub(crate) use switch_camera_model::tracks_of_camera;
#[cfg(any(test, feature = "mcp"))]
pub(crate) use switch_camera_model::ProposalApplied;
pub(crate) use switch_camera_model::{
    monotone_clause, per_image_parameter_list, per_image_parameter_words, refit_change,
    switch_and_retriangulate, switch_refusal_in_version_numbering, ResolvedSwitch,
    SwitchCameraModelRequest, SwitchEnd,
};

#[cfg(test)]
pub(crate) mod tests;

/// What a panel's gesture on a point asked of the app.
///
/// Reported rather than done, for the reason every panel reports its gestures:
/// the panel holds the node borrowed out of [`AppState`] while it draws, and
/// each of these needs that state mutably. Three panels report it -- the 3D
/// viewport's point context menu and its double-click
/// ([`crate::viewer_3d::Viewer3D`]), the Image Detail panel's feature menu
/// and its double-click ([`crate::image_detail::ImageDetail`]), and the
/// Track Table's row point menu
/// ([`crate::track_table_panel::TrackTablePanel`]), which lays out the 3D
/// view's entries but those that act at a pixel ([`crate::point_menu`]) -- so
/// one gesture is one code path wherever it was made. A double-click on a row
/// that names a point, in the Track Table or the Scene tree, is applied as
/// [`PointGesture::EditOnBench`] too (`app::apply_point_open`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PointGesture {
    /// `Edit on Bench` was chosen, or the point was double-clicked: put its
    /// track on the bench and show Track View.
    EditOnBench(PointRef),
    /// An entry of `Retriangulate Point ▸` was chosen: re-solve this point
    /// from its own observations, by the fit the entry names.
    Retriangulate(PointRef, RetriangulateFit),
    /// `Set Endpoint A Here` or `Set Endpoint B Here` was chosen: set that
    /// endpoint of the focused measurement item to the pixel that shows this
    /// spot on the point.
    SetEndpointHere(
        crate::measurements::PointSpot,
        crate::measurements::EndpointSide,
    ),
    /// `New Measurement from Here` was chosen: start a measurement item with
    /// endpoint A at the pixel that shows this spot on the point, and show
    /// Measurement View.
    NewMeasurementHere(crate::measurements::PointSpot),
    /// `Save Patch...` was chosen: ask for a path and write the point as a
    /// patch file ([`crate::save_patch`]).
    SavePatch(PointRef),
}

impl AppState {
    /// Delete the selected point from the node it belongs to.
    ///
    /// A point edit: the version's overlay gains one deleted index, the base is
    /// untouched, and every other index still means what it meant. Returns the
    /// message the caller reports, or `Err` when there is nothing to delete.
    pub(crate) fn delete_selected_point(&mut self) -> Result<(), String> {
        let point = self
            .selected_point
            .ok_or_else(|| "No point is selected.".to_string())?;
        self.delete_point(point)
    }

    /// Delete one point, named by ref: the one-element call of
    /// [`Self::delete_points`].
    pub(crate) fn delete_point(&mut self, point: PointRef) -> Result<(), String> {
        self.delete_points(point.recon, &[point.point])
    }

    /// Delete the points `points` of reconstruction `recon` as one version.
    ///
    /// `points` need not be sorted or unique. Every index is checked before
    /// any is deleted, so a refusal pushes nothing. The version's map is the
    /// sorted unique list, as [`PointMap::Removed`] requires. Its label names
    /// the point when there is one (`Deleted point 7 in <label>`) and counts
    /// them otherwise (`Deleted 3412 points in <label>`). Returns the sentence
    /// the caller reports when there is nothing to delete, an index names no
    /// live point, or the node is busy.
    pub(crate) fn delete_points(&mut self, recon: ReconId, points: &[u32]) -> Result<(), String> {
        let index = self.editable_node_index(recon)?;
        let mut removed = points.to_vec();
        removed.sort_unstable();
        removed.dedup();
        let node = &mut self.scene[index];
        let mut next = node.history.current().clone();
        let label = node.label.clone();
        let text = match removed.as_slice() {
            [] => return Err("No points to delete.".to_string()),
            [one] => {
                next.delete_point(*one)
                    .map_err(|e| format!("Cannot delete that point: {e}"))?;
                format!("Deleted point {one} in {label}")
            }
            many => {
                next.delete_points(many)
                    .map_err(|e| format!("Cannot delete those points: {e}"))?;
                format!("Deleted {} points in {label}", many.len())
            }
        };
        let serial = node
            .history
            .push(next, PointMap::Removed(removed), text.clone());
        let parent = version_before(node, serial);
        self.follow_selection_forward(recon);
        self.action_log
            .record(Kind::Edit, version_step_text(&text, parent, serial));
        Ok(())
    }

    /// Why retriangulating `id` is refused right now, or `None`.
    ///
    /// [`retriangulate_refusal`]'s question asked of a node this state holds,
    /// which is the form the wire and the job want; the Scene tree's menu asks
    /// the free function directly, because the walk that draws it has the node
    /// and not the state.
    pub(crate) fn retriangulate_refusal(&self, id: ReconId) -> Option<String> {
        let busy = self.busy_refusal(id);
        retriangulate_refusal(self.node(id)?, busy.as_deref())
    }

    /// Carry out whatever a panel's gesture on a point asked for.
    ///
    /// Here rather than in the panel for the reason every other panel response
    /// is applied outside it: the panel holds the node borrowed out of this
    /// state while it draws, and each of these needs it mutably.
    ///
    /// The selection moves to the point first in every case, so the rest of the
    /// viewer looks at the point the entry acted on. Opening a menu is not a
    /// gesture here: a right-click selects nothing (G3 of the interaction
    /// rules).
    ///
    /// `from` is the panel the gesture was made in. *Edit on Bench* shows
    /// Track View, and *New Measurement from Here* Measurement View, beside it
    /// rather than over it
    /// ([`AppState::show_panel_beside`]): a double-click on a feature in Image
    /// Detail that brought a Track View tab sharing its node to the front
    /// would hide the image the person was working in.
    pub(crate) fn apply_point_gesture(&mut self, request: PointGesture, from: crate::dock::Tab) {
        let point = match request {
            PointGesture::EditOnBench(point)
            | PointGesture::Retriangulate(point, _)
            | PointGesture::SavePatch(point) => point,
            PointGesture::SetEndpointHere(spot, _) | PointGesture::NewMeasurementHere(spot) => {
                spot.point
            }
        };
        self.select_point(point);
        match request {
            PointGesture::EditOnBench(point) => {
                // The same call ticking Track View's Edit box makes. That
                // box lives inside the panel and so has nothing to raise;
                // this one is reached from the viewport, and a track staged
                // into a panel nobody can see is a gesture with no answer.
                match self.put_point_on_bench(point, None) {
                    Ok(_) => self.show_panel_beside(crate::dock::Tab::TrackView, from),
                    Err(why) => self.action_log.fail(Kind::Bench, why),
                }
            }
            PointGesture::Retriangulate(point, fit) => {
                let _ = self.retriangulate_point(point, fit);
            }
            // After the selection: a point on the item's node keeps the item
            // focused, and one on another node has unfocused it, so the step
            // then refuses, since no measurement is being edited.
            PointGesture::SetEndpointHere(spot, side) => self.set_endpoint_at_point(spot, side),
            // Measurement View beside the panel, as Edit on Bench raises
            // Track View.
            PointGesture::NewMeasurementHere(spot) => self.start_measurement_at_point(spot, from),
            // The dialog is the app's to put up, once the dock has laid out
            // its panels: a modal native dialog inside a tab body would hold
            // the dock borrowed.
            PointGesture::SavePatch(point) => self.request_save_patch(point),
        }
    }

    /// Re-solve one point from its own observations, at the poses and the
    /// lenses its reconstruction already holds, and install the answer as that
    /// node's next version.
    ///
    /// A point edit: the new version's overlay carries the re-solved record and
    /// the base is the same `Arc`, so every index but this one still means what
    /// it meant. Delete-and-re-add gives the point a **new index**, which is why
    /// the map is a [`PointMap::Replaced`] rather than the empty one a deletion
    /// pushes -- a selection, a copied id and a panel's prepared state all
    /// follow the point through it.
    ///
    /// Nothing else moves: no camera, no lens, and no other point. What this
    /// point's observations support at this geometry is the whole of what it
    /// decides. The sentence the Action Log keeps carries the core operation's
    /// status for this point: its outcome in the words
    /// [`RetriangulateOutcome`](sfmtool_core::reconstruction::RetriangulateOutcome)
    /// displays, and the new index where the point was rewritten. A point whose
    /// answer is the geometry it has is not rewritten, says `unchanged`, and
    /// keeps its index.
    ///
    /// `fit` says which of the point's observations the solve reads. Under the
    /// consensus fit the sentence also states the bound and counts the
    /// disagreeing observations, every one of which stays in the track, and
    /// once the row is written the run selects what it found
    /// ([`AppState::select_consensus_found`]); what it found is returned, for
    /// the wire's reply.
    ///
    /// See `specs/gui/edits/retriangulate-point.md`.
    pub(crate) fn retriangulate_point(
        &mut self,
        point: PointRef,
        fit: RetriangulateFit,
    ) -> Result<Option<ConsensusFound>, String> {
        let started = Instant::now();
        // The level the Action Log toolbar's checkbox last left, read as the
        // operation starts so that a change to it takes effect on the next one.
        let collector = Collector::new(self.action_log.detailed_timing());
        match self.retriangulate_point_inner(point, fit, &collector) {
            Ok((message, mut found)) => {
                self.action_log
                    .record_done(Kind::Edit, started, message, collector.take());
                // After the row, as a commit selects the point it wrote.
                if let Some(found) = found.as_mut() {
                    self.select_consensus_found(point.recon, found);
                }
                Ok(found)
            }
            Err(message) => {
                self.action_log.fail(Kind::Edit, message.clone());
                Err(message)
            }
        }
    }

    /// The edit itself: `Ok` carries the Action Log's sentence and what a
    /// consensus run found, `Err` the refusal's sentence.
    fn retriangulate_point_inner(
        &mut self,
        point: PointRef,
        fit: RetriangulateFit,
        collector: &Collector,
    ) -> Result<(String, Option<ConsensusFound>), String> {
        let index = self.editable_node_index(point.recon)?;
        let label = self.scene[index].label.clone();
        let refuse = |why: String| format!("Cannot retriangulate point {}: {why}", point.point);
        if let Some(why) = retriangulate_refusal(&self.scene[index], None) {
            return Err(refuse(why));
        }

        let edited = self.scene[index].history.current();
        // The default bound reads the base's median noise, measured once per
        // base, so the first consensus run on a base is timed with it. It is
        // measured here, on this thread: the gate above admits only a value
        // with inline keypoints, so the measure reads no file and costs about
        // 0.1 µs per observation (`specs/gui/edits/retriangulate-point.md` §
        // "On a worker").
        let (fit_rule, bound) = match fit {
            RetriangulateFit::AllObservations => fit.resolve(edited, &collector.progress()),
            RetriangulateFit::Consensus { .. } => {
                let phase = collector.phase("consensus bound");
                fit.resolve(edited, &phase)
            }
        }
        .map_err(|end| refuse(end.sentence()))?;
        let (next, map, report) = {
            let _phase = collector.phase("retriangulate");
            retriangulate_points(
                edited,
                RetriangulateWhich::These(&[point.point]),
                &RetriangulateOptions {
                    fit: fit_rule,
                    ..Default::default()
                },
                &collector.progress(),
            )
            .map_err(|e| refuse(e.to_string()))?
        };

        // What happened to this one point is what a reader wants to be told
        // about this gesture, and where it went is what an agent needs to find
        // it again: a rewritten point takes a new index.
        let outcome = report
            .point(point.point)
            .map_or_else(String::new, |status| {
                let mut tail = format!(": {}", status.outcome);
                if status.disagreeing > 0 {
                    tail.push_str(&format!(
                        ", {}",
                        retriangulate_fit::disagreeing_kept(status.disagreeing as usize)
                    ));
                }
                if status.new_index != status.index {
                    tail.push_str(&format!(", now point {}", status.new_index));
                }
                if status.released {
                    tail.push_str(", its constraint released");
                }
                tail
            });
        let found = bound.map(|bound| ConsensusFound::from_report(&report, bound));
        let text = format!(
            "Retriangulated point {} in {label}{}",
            point.point,
            fit.label_tail()
        );
        let bound_words = bound.map_or_else(String::new, |bound| format!(" {}", bound.words()));
        let node = &mut self.scene[index];
        let serial = {
            let _phase = collector.phase("push version");
            node.history.push(next, map, text.clone())
        };
        let parent = version_before(node, serial);
        self.follow_selection_forward(point.recon);
        Ok((
            version_step_text(&format!("{text}{bound_words}{outcome}"), parent, serial),
            found,
        ))
    }

    /// Start a retriangulation of every point of `id` on a worker thread.
    ///
    /// A bulk edit: every point's geometry is re-read from its own observations
    /// at the poses and the lenses the value already holds, so the next version
    /// is a whole new base. No point is deleted and none is created, so the
    /// indexes do not move; what the panels cached *about* the geometry is the
    /// caller's to drop, as it is after an adjustment.
    ///
    /// Returns as soon as the worker is running, and **nothing is logged
    /// here**: the entry is the outcome's, written by
    /// [`AppState::poll_background_tasks`] on the frame the answer lands, from
    /// the instant the operation started and in the name of whoever asked for
    /// it. An `Err` is a refusal to *begin*, logged the way the synchronous
    /// edits log theirs.
    ///
    /// `fit` says which of each point's observations the solve reads, and
    /// names the operation: [`Operation::RETRIANGULATE_ALL_POINTS`] for the
    /// fit over every observation,
    /// [`Operation::RETRIANGULATE_ALL_POINTS_CONSENSUS`] for the consensus
    /// fit, whose run selects what it found when it lands.
    pub(crate) fn start_retriangulate_all_points(
        &mut self,
        id: ReconId,
        fit: RetriangulateFit,
    ) -> Result<Option<u64>, String> {
        let operation = match fit {
            RetriangulateFit::AllObservations => Operation::RETRIANGULATE_ALL_POINTS,
            RetriangulateFit::Consensus { .. } => Operation::RETRIANGULATE_ALL_POINTS_CONSENSUS,
        };
        let outcome = match self.retriangulate_all_points_job(id, fit) {
            Ok(job) => self.start_background_task(operation, id, job).map(Some),
            Err(message) => Err(message),
        };
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Edit, message.clone());
        }
        outcome
    }

    /// The retriangulation itself, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    ///
    /// The closure owns what it reads, the way the adjustment's does: the
    /// overlay fold and the solve are pure functions of the value at the cursor,
    /// so what crosses to the worker is a clone of [`EditedReconstruction`]
    /// whose `base` is the very `Arc` the node goes on drawing. A consensus
    /// fit at the default bound measures the base's median noise on the
    /// worker, as its first stage, and runs in rounds
    /// (`retriangulate_fit::retriangulate_every_point`).
    pub(crate) fn retriangulate_all_points_job(
        &self,
        id: ReconId,
        fit: RetriangulateFit,
    ) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        // The gate is the menu entry's own, so the entry and the edit cannot
        // disagree about when the retriangulation can run.
        if let Some(why) = self.retriangulate_refusal(id) {
            return Err(format!(
                "Retriangulate all points of {label} refused: {why}"
            ));
        }
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        Ok(Box::new(move |progress| {
            let refuse =
                |why: String| format!("Retriangulate all points of {label} refused: {why}");

            // The core operation's own three stages nest directly under the
            // operation's, since this `Progress` is at the top of it, and the
            // overlay fold it does is one of them; the consensus fit's rounds
            // each nest them under a round of their own.
            let (next, map, report, bound) =
                match retriangulate_fit::retriangulate_every_point(&edited, fit, progress) {
                    Ok(solved) => solved,
                    // The one end that is not a refusal: the operation was
                    // asked to stop and did, which the log words as a
                    // cancellation rather than as a failure of the solve.
                    Err(retriangulate_fit::RunEnd::Cancelled) => return Finished::Cancelled,
                    Err(retriangulate_fit::RunEnd::Refused(why)) => {
                        return Finished::Failed(refuse(why))
                    }
                };

            let version_label = format!("Retriangulated {label}{}", fit.label_tail());
            let bound_words = bound.map_or_else(String::new, |bound| format!(" {}", bound.words()));
            let text = format!(
                "{version_label}{bound_words}: {}",
                retriangulate_summary(&report)
            );
            // `RetriangulateWhich::All` folds the overlay in, so the value
            // that comes back is a base with nothing over it, and taking it
            // out of the version is a move rather than a materialisation.
            let value = Arc::unwrap_or_clone(next.base);
            match bound {
                None => Finished::Produced {
                    value,
                    map,
                    version_label,
                    text,
                },
                Some(bound) => Finished::Retriangulated(Box::new(Retriangulated {
                    value,
                    map,
                    version_label,
                    text,
                    found: ConsensusFound::from_report(&report, bound),
                })),
            }
        }))
    }

    /// Why pruning `id`'s covered observations is refused right now, or `None`.
    ///
    /// [`prune_covered_refusal`]'s question asked of a node this state holds,
    /// which is the form the wire and the job want; the Scene tree's menu asks
    /// the free function directly, because the walk that draws it has the node
    /// and not the state.
    pub(crate) fn prune_covered_refusal(&self, id: ReconId) -> Option<String> {
        let busy = self.busy_refusal(id);
        prune_covered_refusal(self.node(id)?, busy.as_deref())
    }

    /// Start a prune of `id`'s covered observations on a worker thread.
    ///
    /// A bulk edit: the retired observations and the points left under the bar
    /// are taken out, so the next version is a whole new base and the surviving
    /// points are renumbered. The caller drops its panel-local caches for the
    /// node afterwards, which the frame that installs the version does off
    /// `Polled::installed`.
    ///
    /// Returns as soon as the worker is running, and **nothing is logged
    /// here**: the entry is the outcome's, written by
    /// [`AppState::poll_background_tasks`] on the frame the answer lands, from
    /// the instant the operation started and in the name of whoever asked for
    /// it. An `Err` is a refusal to *begin*, logged the way the synchronous
    /// edits log theirs.
    pub(crate) fn start_prune_covered_observations(
        &mut self,
        id: ReconId,
        options: &PruneCoveredOptions,
    ) -> Result<Option<u64>, String> {
        let outcome = match self.prune_covered_observations_job(id, options) {
            Ok(job) => self
                .start_background_task(Operation::PRUNE_COVERED_OBSERVATIONS, id, job)
                .map(Some),
            Err(message) => Err(message),
        };
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Edit, message.clone());
        }
        outcome
    }

    /// The prune itself, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    ///
    /// The closure owns what it reads, the way the retriangulation's does: the
    /// overlay fold, the rule and the write are pure functions of the value at
    /// the cursor, so what crosses to the worker is a clone of
    /// [`EditedReconstruction`] whose `base` is the very `Arc` the node goes on
    /// drawing, and the options.
    pub(crate) fn prune_covered_observations_job(
        &self,
        id: ReconId,
        options: &PruneCoveredOptions,
    ) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        // The gate is the menu entry's own, so the entry and the edit cannot
        // disagree about when the prune can run.
        if let Some(why) = self.prune_covered_refusal(id) {
            return Err(format!(
                "Prune covered observations in {label} refused: {why}"
            ));
        }
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        let options = *options;
        Ok(Box::new(move |progress| {
            let refuse =
                |why: String| format!("Prune covered observations in {label} refused: {why}");

            // The core operation's own four stages nest directly under the
            // operation's, since this `Progress` is at the top of it, and the
            // overlay fold it does is one of them.
            let (next, map, report) = match prune_covered_observations(&edited, &options, progress)
            {
                Ok(pruned) => pruned,
                // The one error that is not a refusal: the operation was asked
                // to stop and did, which the log words as a cancellation rather
                // than as a failure of the rule.
                Err(PruneCoveredError::Cancelled) => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };

            let version_label = format!("Pruned covered observations in {label}");
            let text = format!("{version_label}: {}", prune_covered_summary(&report));
            if !report.changed {
                // A prune that retires nothing has run and found nothing to do.
                // A version for it would be a row in the history nobody can
                // tell from one that changed the value.
                return Finished::NoChange(text);
            }
            Finished::Produced {
                // The prune folds the overlay in, so the value that comes back
                // is a base with nothing over it, and taking it out of the
                // version is a move rather than a materialisation.
                value: Arc::unwrap_or_clone(next.base),
                map,
                version_label,
                text,
            }
        }))
    }

    /// The patch radius a gesture that names none takes for `image`, in that
    /// image's pixels: what a cluster seeded at a pixel of it is cut at.
    ///
    /// Data-derived, because the scale a patch wants is the scale the
    /// reconstruction already works at in that view: the median pixel radius of
    /// the patches this image's own observations project to, or the median over
    /// every observation of the node when this image has none, or
    /// [`FALLBACK_PATCH_RADIUS_PX`] when the node has no patch frames at all.
    pub(crate) fn default_patch_radius(&self, image: ImageRef) -> f32 {
        let Some(node) = self.node(image.recon) else {
            return FALLBACK_PATCH_RADIUS_PX;
        };
        let edited = node.history.current();
        median_projected_radius(edited, Some(image.index()))
            .or_else(|| median_projected_radius(edited, None))
            .unwrap_or(FALLBACK_PATCH_RADIUS_PX)
    }

    /// Delete one image, and with it its observations and any track that is
    /// left with none.
    ///
    /// A bulk edit: the node's next version is a whole new base, so every
    /// image index at or after the deleted one moves down by one and the
    /// surviving points are renumbered. The caller drops its panel-local caches
    /// for the node afterwards, exactly as it does when a node is closed.
    ///
    /// The bench moves with the image set, in the same version
    /// ([`sfmtool_core::bench::Bench::delete_image`]): bench observations in
    /// the deleted image are dropped, those in later images move down by one,
    /// and an item whose observations were all in the deleted image is
    /// discarded. An undo brings back the bench as it was, with the image.
    ///
    /// The entry carries the four stages a bulk edit has -- the overlay fold,
    /// the subset itself, the row map read off its two values, and the version
    /// push -- and is recorded with
    /// [`crate::action_log::ActionLog::record_done`] from the instant below, so
    /// the row says what the edit cost rather than what writing the row cost.
    pub(crate) fn delete_image(&mut self, image: ImageRef) -> Result<(), String> {
        let started = Instant::now();
        // The level the Action Log toolbar's checkbox last left, read as the
        // operation starts so that a change to it takes effect on the next one.
        let collector = Collector::new(self.action_log.detailed_timing());
        let index = self.editable_node_index(image.recon)?;
        let removed = image.image;
        let node = &self.scene[index];
        let edited = node.history.current();
        if removed as usize >= edited.image_count() {
            return Err("That image is no longer in the reconstruction.".to_string());
        }
        if edited.image_count() == 1 {
            return Err(format!(
                "{} has only one image; deleting it would leave nothing.",
                node.label
            ));
        }
        let name = node.recon().image_set.images[removed as usize].name.clone();

        // Materialise only when there is an overlay to fold in; an empty one
        // materialises to its own base, and the subset can read that directly.
        let (materialised, mat_map) = if !edited.has_edits() {
            (None, None)
        } else {
            let _phase = collector.phase("materialise");
            let (value, map) = edited.materialize();
            (Some(value), Some(PointMap::Rows(map)))
        };
        let source: &SfmrReconstruction = match materialised.as_ref() {
            Some(value) => value,
            None => &edited.base,
        };

        let keep: Vec<u32> = (0..source.image_count() as u32)
            .filter(|&i| i != removed)
            .collect();
        // The measurements move with the image set, which the selected one
        // follows below.
        let measurement_rows =
            crate::measurements::distance_rows_after_deleting_image(source, removed);
        let subset = {
            let _phase = collector.phase("subset");
            source
                .subset_by_image_indices(&keep, true)
                .map_err(|e| format!("Cannot delete that image: {e}"))?
        };

        // Where each image of `source` went, which is the keep list read the
        // other way round: the deleted one goes nowhere, and everything past it
        // moves down by one.
        let mut image_map: Vec<Option<u32>> = vec![None; source.image_count()];
        for (new, &old) in keep.iter().enumerate() {
            image_map[old as usize] = Some(new as u32);
        }
        // The subset says nothing about which points it dropped, so the map is
        // read off its input and its output.
        let subset_map = {
            let _phase = collector.phase("row map");
            RowMap::by_scan(source, &subset, Some(&image_map))
                .map_err(|e| format!("Cannot delete that image: {e}"))?
        };

        let mut steps = Vec::new();
        steps.extend(mat_map);
        steps.push(PointMap::Rows(subset_map));
        let map = PointMap::Chain(steps);

        // The bench's observations name images by the same indexes, so they
        // move down with the image set: the observations in the deleted image are
        // dropped, and a track left with none is discarded.
        let (bench, deletion) = node.history.current_bench().delete_image(removed);
        let bench = if deletion.changed() {
            Arc::new(bench)
        } else {
            Arc::clone(node.history.current_bench())
        };

        let label = node.label.clone();
        let text = format!(
            "Deleted image {name} from {label}{}",
            bench_deletion_text(&deletion)
        );
        // Read before the new base is installed, so the photograph on screen
        // can be found again in it. Deleting the selected image itself leaves
        // no such photograph, and the selection clears.
        let carried = self.selected_image_name(image.recon);
        let node = &mut self.scene[index];
        let serial = {
            let _phase = collector.phase("push version");
            node.history.push_renumbering(
                Some(EditedReconstruction::new(Arc::new(subset))),
                bench,
                None,
                map,
                crate::document::MeasurementMap::of(
                    crate::measurements::MeasurementKind::Distance,
                    measurement_rows.clone(),
                ),
                text.clone(),
                None,
            )
        };
        let parent = version_before(node, serial);
        self.follow_selection_forward(image.recon);
        self.follow_measurement_rows(image.recon, &measurement_rows);
        // The selected observations are indexes into the focused track's list,
        // which the delete may have shortened, so they follow it; a focused
        // track the delete discarded is unfocused.
        self.follow_bench_rows(image.recon, &deletion);
        self.settle_focused_item(image.recon);
        // Every image index at or past the deleted one moved, so a cached
        // texture named by one of them is now a statement about a different
        // image. The node keeps its identity; what it held about images does
        // not -- and the selection follows the *photograph* rather than the
        // index, which is what an index that moved cannot do for itself.
        self.forget_images_of(image.recon);
        self.follow_image_selection(image.recon, carried.as_deref());
        self.action_log.record_done(
            Kind::Edit,
            started,
            version_step_text(&text, parent, serial),
            collector.take(),
        );
        Ok(())
    }

    /// Re-estimate `image`'s pose against the rest of `source` and install the
    /// answer as `source`'s next version.
    ///
    /// A bulk edit: the resection re-poses one image and re-triangulates the
    /// points it observes, so the next version is a whole new base and the map
    /// is the one `RowMap::by_scan` reads off the call's input and output. The
    /// image set does not move -- a resection re-poses an image, it does not
    /// remove one -- so image indexes, the image and camera selections, and the
    /// decoded pixels keyed by them all still mean what they meant.
    ///
    /// The correspondences are the tracks and the clusters of the node's
    /// cluster-patches file together, so the step needs that file to be
    /// current: a missing or stale one is refused in
    /// [`AppState::resect_image_refusal`]'s words, which are the greyed menu
    /// entry's, and nothing falls back to the tracks alone.
    ///
    /// A refused *estimate* pushes no version: installed as the original it
    /// would be a version that moved the points and left the pose alone. See
    /// `specs/gui/edits/resect-image.md`.
    ///
    /// Records its own outcome, success or refusal, as one Action Log entry;
    /// the `Err` is for the caller to know the node's caches are still good, not
    /// to be logged again.
    ///
    /// The entry carries the stages a bulk edit has -- the overlay fold, the
    /// resection itself, the row map read off its two values, and the version
    /// push -- after the read of the cluster-patches file, and is recorded with
    /// [`crate::action_log::ActionLog::record_done`] from the instant below, so
    /// the row says what the resection cost rather than what writing the row
    /// cost.
    pub(crate) fn resect_image(&mut self, source: ReconId, image: usize) -> Result<(), String> {
        let started = Instant::now();
        // The level the Action Log toolbar's checkbox last left, read as the
        // operation starts so that a change to it takes effect on the next one.
        let collector = Collector::new(self.action_log.detailed_timing());
        if let Some(why) = self.edit_refusal(source) {
            return Err(why);
        }
        match self.resect_image_inner(source, image, &collector) {
            Ok(message) => {
                self.action_log
                    .record_done(Kind::Edit, started, message, collector.take());
                Ok(())
            }
            Err(message) => {
                self.action_log.fail(Kind::Edit, message.clone());
                Err(message)
            }
        }
    }

    /// The edit itself: `Ok` carries the Action Log's sentence, `Err` the
    /// refusal's.
    fn resect_image_inner(
        &mut self,
        source: ReconId,
        image: usize,
        collector: &Collector,
    ) -> Result<String, String> {
        let index = self.node_index(source)?;
        let label = self.scene[index].label.clone();
        let name = self.scene[index]
            .recon()
            .image_set
            .images
            .get(image)
            .map(|i| i.name.clone())
            .ok_or_else(|| "That image is no longer in the reconstruction.".to_string())?;
        let basename = crate::resect::basename(&name).to_string();
        // The file's state as the node stands, then the one refusal the menu
        // greys the entry with.
        self.refresh_index_files(source);
        if let Some(why) = self.resect_image_refusal(ImageRef::new(source, image)) {
            return Err(crate::resect::failure_message(&basename, &label, &why));
        }
        let clusters = {
            let _phase = collector.phase("read cluster patches");
            let path = self
                .cluster_patches(source)
                .map(|file| file.path.clone())
                .expect("a current file is open");
            sfmtool_matches_format::read_matches(&path).map_err(|e| {
                crate::resect::failure_message(
                    &basename,
                    &label,
                    &format!("cannot read {}: {e}", path.display()),
                )
            })?
        };

        // Materialise only when there is an overlay to fold in; an empty one
        // materialises to its own base, which the resection can read directly.
        let edited = self.scene[index].history.current();
        let (materialised, mat_map) = if !edited.has_edits() {
            (None, None)
        } else {
            let _phase = collector.phase("materialise");
            let (value, map) = edited.materialize();
            (Some(value), Some(PointMap::Rows(map)))
        };
        let source_value: &SfmrReconstruction = match materialised.as_ref() {
            Some(value) => value,
            None => &self.scene[index].history.current().base,
        };

        // One row over the kernel, which takes no `Progress` of its own: the
        // stages inside it are not reachable from here, and this is the row
        // that keeps the resection's own time out of `elsewhere` until they
        // are.
        let outcome = {
            let _phase = collector.phase("resect");
            crate::resect::resect_image_in_place(
                source_value,
                image,
                crate::resect::ResectSource::TracksAndClusters(&clusters),
                &crate::resect::ResectImageOptions::default(),
            )
        };
        let (resected, report) = outcome.map_err(|error| {
            crate::resect::failure_message(&basename, &label, &error.to_string())
        })?;

        // The resection may drop a point it could neither re-triangulate nor
        // hold out, and says nothing about which; the map is read off its input
        // and its output. The image set is untouched, so no image map.
        let scan = {
            let _phase = collector.phase("row map");
            RowMap::by_scan(source_value, &resected, None)
                .map_err(|e| crate::resect::failure_message(&basename, &label, &e.to_string()))?
        };
        let mut steps = Vec::new();
        steps.extend(mat_map);
        steps.push(PointMap::Rows(scan));
        let map = PointMap::Chain(steps);

        let text = format!("Resected {basename} ({label})");
        let node = &mut self.scene[index];
        let serial = {
            let _phase = collector.phase("push version");
            node.history.push(
                EditedReconstruction::new(Arc::new(resected)),
                map,
                text.clone(),
            )
        };
        let parent = version_before(node, serial);
        self.follow_selection_forward(source);
        Ok(version_step_text(
            &format!("{text}: {}", crate::resect::outcome_summary(&report)),
            parent,
            serial,
        ))
    }

    /// Put `image` at `world_from_camera`, and install the answer as its node's
    /// next version.
    ///
    /// The pose is in the **node's own frame**, never the displayed one: the
    /// viewport divides its own pose by the node's `Align to…` transform before
    /// calling, so this method and the offline binding take the same thing (see
    /// `crate::camera_lock::pending_pose`).
    ///
    /// A bulk edit: a pose lives in the base, and the tracks the image observes
    /// are re-triangulated around it, so the next version is a whole new base
    /// under the row map `RowMap::by_scan` reads off the call's input and
    /// output. The move deletes and creates no points, so that scan produces
    /// the identity map -- it is still run rather than assumed, because the map
    /// is a fact about the two values and not about this method.
    ///
    /// The image set does not move, so image indexes and the selections and
    /// decodes keyed by them all still mean what they meant; what the panels
    /// cached *about* the geometry is the caller's to drop, as it is after the
    /// resection and the adjustment. Records its own outcome as one Action Log
    /// entry; the `Err` is for the caller to know the node's caches are still
    /// good, not to be logged again.
    ///
    /// The entry carries the four stages a bulk edit has -- the overlay fold,
    /// the move itself, the row map read off its two values, and the version
    /// push -- and is recorded with
    /// [`crate::action_log::ActionLog::record_done`] from the instant below, so
    /// the row says what the move cost rather than what writing the row cost.
    pub(crate) fn move_camera(
        &mut self,
        image: ImageRef,
        world_from_camera: &sfmtool_core::Se3Transform,
    ) -> Result<(), String> {
        let started = Instant::now();
        // The level the Action Log toolbar's checkbox last left, read as the
        // operation starts so that a change to it takes effect on the next one.
        let collector = Collector::new(self.action_log.detailed_timing());
        if let Some(why) = self.busy_refusal(image.recon) {
            return Err(why);
        }
        match self.move_camera_inner(image, world_from_camera, &collector) {
            Ok(message) => {
                self.action_log
                    .record_done(Kind::Edit, started, message, collector.take());
                Ok(())
            }
            Err(message) => {
                self.action_log.fail(Kind::Edit, message.clone());
                Err(message)
            }
        }
    }

    /// The edit itself: `Ok` carries the Action Log's sentence, `Err` the
    /// refusal's.
    fn move_camera_inner(
        &mut self,
        image: ImageRef,
        world_from_camera: &sfmtool_core::Se3Transform,
        collector: &Collector,
    ) -> Result<String, String> {
        let index = self.node_index(image.recon)?;
        let label = self.scene[index].label.clone();
        let name = self.scene[index]
            .recon()
            .image_set
            .images
            .get(image.index())
            .map(|i| i.name.clone())
            .ok_or_else(|| "That image is no longer in the reconstruction.".to_string())?;
        let basename = crate::resect::basename(&name).to_string();
        let refuse = |why: String| format!("Cannot move {basename} ({label}): {why}");

        // Materialise only when there is an overlay to fold in; an empty one
        // materialises to its own base, which the move can read directly.
        let edited = self.scene[index].history.current();
        let (materialised, mat_map) = if !edited.has_edits() {
            (None, None)
        } else {
            let _phase = collector.phase("materialise");
            let (value, map) = edited.materialize();
            (Some(value), Some(PointMap::Rows(map)))
        };
        let source: &SfmrReconstruction = match materialised.as_ref() {
            Some(value) => value,
            None => &self.scene[index].history.current().base,
        };

        // One row over the kernel, which takes no `Progress` of its own: the
        // re-triangulation inside it is where a slow move's time goes, and this
        // is what keeps that time out of `elsewhere`.
        let (moved, report) = {
            let _phase = collector.phase("move camera");
            sfmtool_core::move_camera(source, image.index(), world_from_camera)
                .map_err(|e| refuse(e.to_string()))?
        };
        // The move deletes and creates no points, so this scan is the identity
        // map -- read off the two values rather than asserted. The image set
        // is untouched, so no image map.
        let scan = {
            let _phase = collector.phase("row map");
            RowMap::by_scan(source, &moved, None).map_err(|e| refuse(e.to_string()))?
        };
        let mut steps = Vec::new();
        steps.extend(mat_map);
        steps.push(PointMap::Rows(scan));
        let map = PointMap::Chain(steps);

        let mut text = format!(
            "Moved camera {basename} ({label}): {:.2} deg, {}",
            report.rotation_deg,
            match report.translation_scene {
                Some(scene) => format!("{:.3} scene units", Readable(scene)),
                None => format!("{:.4}", Readable(report.translation)),
            }
        );
        if report.retriangulated > 0 {
            text.push_str(&format!(", {} points re-solved", report.retriangulated));
        }
        let node = &mut self.scene[index];
        let serial = {
            let _phase = collector.phase("push version");
            node.history.push(
                EditedReconstruction::new(Arc::new(moved)),
                map,
                text.clone(),
            )
        };
        let parent = version_before(node, serial);
        self.follow_selection_forward(image.recon);
        let residual = match (report.residual_before_px, report.residual_after_px) {
            (Some(before), Some(after)) => {
                format!(", residual {:.1} → {:.1} px", before[0], after[0])
            }
            _ => String::new(),
        };
        Ok(version_step_text(
            &format!("{text}{residual}"),
            parent,
            serial,
        ))
    }

    /// Start a bundle adjustment of `id`'s current value on a worker thread.
    ///
    /// A bulk edit: every posed image's pose, every point's position and, when
    /// the options release them, the cameras' focals and lens distortion move
    /// together, so the next version is a whole new base under the row map `RowMap::by_scan` reads off
    /// the call's input and output. The map is not decoration here -- a point
    /// the solve leaves unsupported is deleted, and the map is what carries a
    /// selection over that.
    ///
    /// Returns as soon as the worker is running, and **nothing is logged
    /// here**: the entry is the outcome's, written by
    /// [`AppState::poll_background_tasks`] on the frame the answer lands, from the
    /// instant the operation started and in the name of whoever asked for it.
    /// What this returns an `Err` for is a refusal to *begin*, which is logged
    /// like the refusals the edit used to write itself.
    ///
    /// The image set does not move, so image indexes and the selections keyed
    /// by them still mean what they meant.
    ///
    /// `decision_steps` is the dialog's checkbox and the wire's switch of the
    /// same name: on, the adjustment in passes runs under `options.passes`;
    /// off, `options.passes` is replaced by one plain solve over every
    /// observation ([`crate::bundle_adjust_prompt::passes_options`]).
    pub(crate) fn start_bundle_adjust(
        &mut self,
        id: ReconId,
        options: &sfmtool_core::BundleAdjustOptions,
        decision_steps: bool,
    ) -> Result<Option<u64>, String> {
        let outcome = match self.bundle_adjust_job(id, options, decision_steps) {
            Ok(job) => self
                .start_background_task(Operation::BUNDLE_ADJUST, id, job)
                .map(Some),
            Err(message) => Err(message),
        };
        match &outcome {
            // The dialog opens on this node with the decision steps as the
            // last adjustment of it ran them.
            Ok(_) => self
                .bundle_adjust_prompt
                .remember_decision_steps(id, decision_steps),
            Err(message) => self.action_log.fail(Kind::Edit, message.clone()),
        }
        outcome
    }

    /// The adjustment itself, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through:
    /// everything between the value at the cursor and the version the GUI
    /// thread will push.
    ///
    /// The closure owns what it reads. The overlay fold, the solve and the row
    /// map are all pure functions of the value at the cursor, so what crosses
    /// to the worker is a clone of [`EditedReconstruction`] -- whose `base` is
    /// the very `Arc` the node goes on drawing, not a copy of it -- and the
    /// options. There is no reference into the scene here, and so nothing for
    /// the GUI thread to be kept out of.
    ///
    /// Refuses before the worker exists, so a refusal is immediate and in the
    /// same words the menu's own gate uses. `decision_steps` is
    /// [`AppState::start_bundle_adjust`]'s.
    pub(crate) fn bundle_adjust_job(
        &self,
        id: ReconId,
        options: &sfmtool_core::BundleAdjustOptions,
        decision_steps: bool,
    ) -> Result<Job, String> {
        let node = &self.scene[self.editable_node_index(id)?];
        let label = node.label.clone();
        // The gate is the menu entry's own, so the entry and the edit cannot
        // disagree about when the adjustment can run.
        if let Some(why) = crate::bundle_adjust_prompt::refusal(node.history.current()) {
            return Err(format!("Bundle adjust of {label} refused: {why}"));
        }
        let edited = node.history.current().clone();
        let mut options = options.clone();
        if !decision_steps {
            options.passes = crate::bundle_adjust_prompt::passes_options(false);
        }
        Ok(Box::new(move |progress| {
            let refuse = |why: String| format!("Bundle adjust of {label} refused: {why}");

            // Materialise only when there is an overlay to fold in; an empty
            // one materialises to its own base, which the solve can read
            // directly.
            let (materialised, mat_map) = if !edited.has_edits() {
                (None, None)
            } else {
                let _phase = progress.phase("materialise");
                let (value, map) = edited.materialize();
                (Some(value), Some(map))
            };
            let source: &SfmrReconstruction = match materialised.as_ref() {
                Some(value) => value,
                None => &edited.base,
            };

            // The kernel's own four stages nest directly under the operation's,
            // since this `Progress` is at the top of it.
            let (adjusted, report) = match sfmtool_core::bundle_adjust(source, &options, progress) {
                Ok(solved) => solved,
                // The one error that is not a refusal: the operation was asked
                // to stop and did, which the log words as a cancellation rather
                // than as a failure of the solve.
                Err(sfmtool_core::reconstruction::bundle_adjust::BundleAdjustError::Cancelled) => {
                    return Finished::Cancelled
                }
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };
            // The solve drops the points it left unsupported and says how many,
            // not which; the map is read off its input and its output. The image
            // set is untouched, so no image map.
            let scan = {
                let _phase = progress.phase("row map");
                match RowMap::by_scan(source, &adjusted, None) {
                    Ok(scan) => scan,
                    Err(e) => return Finished::Failed(refuse(e.to_string())),
                }
            };
            // The passes' lists, in the indexes of the version before and of
            // the one this pushes; each list also goes into the entry's
            // breakdown as a row, where the entry's own text names only the
            // first few images.
            let passes = report.passes.as_ref().map(|passes| {
                AdjustedPasses::of(passes, decision_steps, source, mat_map.as_ref(), &scan)
            });
            let image_name = |i: usize| {
                source
                    .image_set
                    .images
                    .get(i)
                    .map_or_else(|| format!("image {i}"), |image| image.name.clone())
            };
            let passes_text = passes
                .as_ref()
                .map_or(String::new(), |passes| passes.clause(image_name));
            for row in passes
                .as_ref()
                .map(|passes| passes.rows(image_name))
                .unwrap_or_default()
            {
                sfmtool_core::progress_info!(progress, "{row}");
            }

            let mut steps = Vec::new();
            steps.extend(mat_map.map(PointMap::Rows));
            steps.push(PointMap::Rows(scan));
            let map = PointMap::Chain(steps);

            let version_label =
                format!("Bundle adjusted {label}{}", release_clause(&report.cameras));
            let focal = focal_changes(&report.cameras);
            let principal_point = principal_point_changes(&report.cameras);
            let image_prior = image_prior_clause(
                &report.cameras,
                |c| {
                    let camera = &adjusted.image_set.cameras[c];
                    f64::from(camera.width.min(camera.height))
                },
                |c| adjusted.image_set.cameras[c].focal_lengths().0,
            );
            let scanlines = scanlines_clause(&report.cameras);
            let free_points = free_point_clause(report.free_point_decision.as_ref());
            let deleted = if report.points_deleted > 0 {
                format!(", {} points deleted", report.points_deleted)
            } else {
                String::new()
            };
            // Both medians are over the observations of the points the
            // adjustment kept, so they compare with each other; where it
            // deleted points that is not every observation that went in, and
            // not the population of the breakdown's `residuals before` row,
            // so the line says which.
            let over = if report.points_deleted > 0 {
                format!(
                    " over the {} points kept",
                    report.points.saturating_sub(report.points_deleted)
                )
            } else {
                String::new()
            };
            let text = format!(
                "{version_label}: {} images, {} points, {} observations, median residual {:.3} → {:.3} px{over}{passes_text}{focal}{principal_point}{image_prior}{scanlines}{free_points}{deleted}",
                report.images,
                report.points,
                report.observations,
                report.median_residual_before,
                report.median_residual_after,
            );
            Finished::BundleAdjusted(Box::new(crate::background::BundleAdjusted {
                value: adjusted,
                map,
                version_label,
                text,
                cameras: report.cameras,
                passes,
            }))
        }))
    }

    /// Why converting `id` to `embedded_patches` is refused right now, or
    /// `None`.
    ///
    /// [`convert_refusal`]'s question asked of a node this state holds, which
    /// is the form the wire and the job want; the Scene tree's menu asks the
    /// free function directly, because the walk that draws it has the node and
    /// not the state.
    pub(crate) fn convert_to_embedded_patches_refusal(&self, id: ReconId) -> Option<String> {
        let busy = self.busy_refusal(id);
        convert_refusal(self.node(id)?, busy.as_deref())
    }

    /// Start converting `id`'s current value from `sift_files` to
    /// `embedded_patches` on a worker thread.
    ///
    /// A bulk edit: every point keeps its index, its
    /// position and its track, and what changes is how each observation is
    /// located -- a `(u, v)` patch frame per point from the mean viewing
    /// direction, each observation's keypoint copied verbatim from its `.sift`
    /// detection, and each image's identity hash read from the `.sift`
    /// metadata. It uses `sfm xform --to-embedded-patches`'s frame defaults
    /// ([`CONVERSION_EXTENT`]), then renders the patch bitmap column from the
    /// available photographs. Unlike the display-only bitmaps made on open,
    /// this column belongs to the new version and is saved with it.
    ///
    /// Returns as soon as the worker is running, and **nothing is logged
    /// here**: the entry is the outcome's, written by
    /// [`AppState::poll_background_tasks`] on the frame the answer lands. An
    /// `Err` is a refusal to *begin*, logged the way the synchronous edits log
    /// theirs.
    pub(crate) fn start_convert_to_embedded_patches(
        &mut self,
        id: ReconId,
    ) -> Result<Option<u64>, String> {
        let outcome = match self.convert_to_embedded_patches_job(id) {
            Ok(job) => self
                .start_background_task(Operation::TO_EMBEDDED_PATCHES, id, job)
                .map(Some),
            Err(message) => Err(message),
        };
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Edit, message.clone());
        }
        outcome
    }

    /// The conversion itself, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    ///
    /// The closure owns what it reads, the way the adjustment's does: the
    /// overlay fold and the conversion are pure functions of the value at the
    /// cursor, so what crosses to the worker is a clone of
    /// [`EditedReconstruction`] whose `base` is the very `Arc` the node goes on
    /// drawing.
    pub(crate) fn convert_to_embedded_patches_job(&self, id: ReconId) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        if let Some(why) = self.convert_to_embedded_patches_refusal(id) {
            return Err(format!(
                "Convert to embedded patches of {label} refused: {why}"
            ));
        }
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        let photographs = Arc::clone(&self.photographs);
        Ok(Box::new(move |progress| {
            let refuse =
                |why: String| format!("Convert to embedded patches of {label} refused: {why}");

            // Materialise only when there is an overlay to fold in; an empty
            // one materialises to its own base, which the conversion can read
            // directly.
            let (materialised, mat_map) = if !edited.has_edits() {
                (None, None)
            } else {
                let _phase = progress.phase("materialise");
                let (value, map) = edited.materialize();
                (Some(value), Some(PointMap::Rows(map)))
            };
            let source: &SfmrReconstruction = match materialised.as_ref() {
                Some(value) => value,
                None => &edited.base,
            };

            let [conversion, bitmaps] = progress.split([1.0, 1.0]);
            let mut converted =
                match source.to_embedded_patches(CONVERSION_NORMAL, CONVERSION_EXTENT, &conversion)
                {
                    Ok(converted) => converted,
                    // The one error that is not a refusal: the operation was asked
                    // to stop and did, which the log words as a cancellation.
                    Err(sfmtool_core::reconstruction::ReconstructionError::Cancelled) => {
                        return Finished::Cancelled
                    }
                    Err(e) => return Finished::Failed(refuse(e.to_string())),
                };
            conversion.set_fraction(1.0);
            let bitmap_phase = bitmaps.phase("patch bitmaps");
            match super::open::render_patch_bitmaps(&converted, &photographs, &bitmap_phase) {
                Ok(Some(column)) => {
                    // The bitmaps are the converted value's own, saved with
                    // it rather than shown for display, so the references the
                    // render picked are recorded with them.
                    converted.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(column.bitmaps));
                    converted.point_set.patch_bitmaps_for_display = false;
                    converted.point_set.display_only_references = None;
                    converted.point_set.reference_observations =
                        Some(column.reference_observations);
                    // The render is at the patch surface's resolution where
                    // the value holds one; a surface at another leaves every
                    // patch unmeasured at the bitmaps', which share its texel
                    // grid.
                    converted
                        .point_set
                        .make_patch_surface_unmeasured_at_bitmap_resolution();
                }
                Ok(None) => {}
                Err(PhotographReadError::Cancelled) => return Finished::Cancelled,
                Err(e) => {
                    return Finished::Failed(refuse(format!("a photograph could not be read: {e}")))
                }
            }

            // The identity, stated rather than scanned. The conversion keeps
            // every point at its own index, and `RowMap::by_scan` could not
            // read that off these two values anyway: it identifies a sighting
            // by its feature index, which is exactly the column the conversion
            // replaces, so it would fall back to matching on images alone.
            let mut steps = Vec::new();
            steps.extend(mat_map);
            steps.push(PointMap::Removed(Vec::new()));
            let map = PointMap::Chain(steps);

            let version_label = format!("Converted {label} to embedded patches");
            let text = format!(
                "{version_label}: {} points framed, {} images read",
                converted.point_count(),
                converted.image_count(),
            );
            Finished::Produced {
                value: converted,
                map,
                version_label,
                text,
            }
        }))
    }

    /// Step `id`'s cursor back one version.
    ///
    /// The entry carries the three stages a cursor move has (the step itself,
    /// the selection following it, and the image caches the version it left
    /// behind was holding); [`AppState::move_cursor`] says how they are timed.
    pub(crate) fn undo(&mut self, id: ReconId) -> Result<(), String> {
        self.move_cursor(id, CursorMove::Undo, |node| {
            if !node.history.can_undo() {
                return Err(format!("Nothing to undo in {}.", node.label));
            }
            Ok(node.history.cursor() - 1)
        })
    }

    /// Step `id`'s cursor forward one version.
    ///
    /// The same three stages [`AppState::undo`] reports, under `redo`.
    pub(crate) fn redo(&mut self, id: ReconId) -> Result<(), String> {
        self.move_cursor(id, CursorMove::Redo, |node| {
            if !node.history.can_redo() {
                return Err(format!("Nothing to redo in {}.", node.label));
            }
            Ok(node.history.cursor() + 1)
        })
    }

    /// Move `id`'s cursor straight to the version with serial `serial`.
    ///
    /// The move is one action to the user and one Action Log entry, and it is
    /// the sequence of undos or redos that separates the two versions to
    /// everything that follows a map: the cursor is walked one step at a time
    /// and the selection is put through each step's map in turn, so a jump over
    /// three edits lands the selection exactly where three undos would have.
    /// Refused as a whole when any version it would pass through, the
    /// destination included, has had its value released by the budget: there is
    /// nothing there to show.
    ///
    /// It reports the stages [`AppState::undo`] does, and because the walk is a
    /// loop each of them folds into one row carrying the number of steps.
    pub(crate) fn jump_to_version(
        &mut self,
        id: ReconId,
        serial: VersionSerial,
    ) -> Result<(), String> {
        self.move_cursor(id, CursorMove::GoTo, |node| {
            let Some(target) = node.history.position_of(serial) else {
                return Err(format!("{serial} is not a version of {}.", node.label));
            };
            let cursor = node.history.cursor();
            if target == cursor {
                return Err(format!("{serial} is already what {} shows.", node.label));
            }
            let span = target.min(cursor)..=target.max(cursor);
            if node.history.versions()[span]
                .iter()
                .any(|v| v.value.is_none())
            {
                return Err(format!(
                    "Cannot go to {serial}: its value, or one on the way to it, was released to keep {} inside the history budget.",
                    node.label
                ));
            }
            Ok(target)
        })
    }

    /// Where `id` sits in the scene, for an operation about to change it: the
    /// node's busy refusal first, then an open camera model proposal's
    /// ([`AppState::edit_refusal`]), then [`NOT_LOADED`].
    ///
    /// Busy comes first because it is the reason that will still be true a
    /// moment later, and it is the order [`convert_refusal`] and
    /// [`retriangulate_refusal`] ask in. An MCP edit has applied an open
    /// proposal by the time it gets here, so only a gesture in the window,
    /// whose menu entry was greyed, meets the proposal's refusal.
    fn editable_node_index(&self, id: ReconId) -> Result<usize, String> {
        if let Some(why) = self.edit_refusal(id) {
            return Err(why);
        }
        self.node_index(id)
    }

    /// The one walk behind undo, redo and a jump: refuse, or move `id`'s cursor
    /// to the position `target` names one version at a time, and write the
    /// move's one Action Log entry.
    ///
    /// `target` is the move's own gate, asked of the node once it is known to
    /// be free and loaded; its `Err` is the refusal the caller hands back, and
    /// nothing is logged here for it. It answers a position other than the
    /// cursor whose span holds no released value, which is what lets the walk
    /// take every step it starts.
    ///
    /// The entry is recorded from the instant the move was asked for, so the
    /// row says what the move cost rather than what writing the row cost. Under
    /// the move's own phase, `history step` and `selection follow` run once per
    /// step and `forget images` once at the end, so an undo or a redo reports
    /// each once and a jump folds each of the first two into one row carrying
    /// the number of steps.
    fn move_cursor(
        &mut self,
        id: ReconId,
        kind: CursorMove,
        target: impl FnOnce(&crate::scene::SceneNode) -> Result<usize, String>,
    ) -> Result<(), String> {
        let started = Instant::now();
        let collector = Collector::new(self.action_log.detailed_timing());
        // Busy, but not the proposal's refusal: a move of the cursor drops an
        // open proposal rather than waiting on it, once the move is known to
        // be one it can make.
        if let Some(why) = self.busy_refusal(id) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let target = target(&self.scene[index])?;
        self.drop_camera_model_proposal(id, crate::camera_model_proposal::Dropped::HistoryMoved);
        let left = self.scene[index].history.current_version();
        let (from, left_label) = (left.serial, left.label.clone());
        // Read before the walk: it names the photograph in the version the
        // cursor is leaving, and what it is for is finding that photograph
        // again in the one it lands on.
        let carried = self.selected_image_name(id);
        // Whether the selected measurement is a focused measurement item's
        // origin before the move (both `None` where its row is gone counts):
        // only then does the move keep it so. A selection the person cleared
        // while the item stayed focused stays cleared.
        let tracks_origin = self.focused_item().is_some_and(|f| f.node == id)
            && self.focused_item_kind() == Some(sfmtool_core::bench::ItemKind::Measurement)
            && self.selected_measurement == self.focused_measurement_origin();
        let step = collector.phase(kind.phase());
        while self.scene[index].history.cursor() != target {
            let node = &mut self.scene[index];
            let stepping_back = target < node.history.cursor();
            let stepped = {
                let _phase = step.phase("history step");
                node.history.step_towards(target)
            };
            let Some((left, _)) = stepped else {
                break;
            };
            let _phase = step.phase("selection follow");
            if stepping_back {
                self.follow_selection_backward(id, left);
                self.follow_measurement_step(id, left, true);
            } else {
                self.follow_selection_forward(id);
                let landed = self.scene[index].history.current_version().serial;
                self.follow_measurement_step(id, landed, false);
            }
            // Per step rather than once at the end, so the stage's row counts
            // the steps like every other stage's. The name is the one the move
            // started from at each of them, so what decides is the version the
            // walk comes to rest on.
            self.follow_image_selection(id, carried.as_deref());
        }
        // The selected observations are indexes into a track as the version
        // left held it, and the version landed on may hold another list for
        // the same item.
        self.clear_bench_rows(id);
        // The focused item stays focused while the version landed on holds
        // it, and is unfocused otherwise; the move's own row says what
        // happened.
        self.settle_focused_item(id);
        // While a measurement item is focused and its origin was the
        // selection, the selected measurement is its origin at the cursor, or
        // none where that row is gone: an undo that brings the row back
        // selects it again. Assigned directly, so no row is written beside
        // the move's own.
        let focused_here = self.focused_item().is_some_and(|f| f.node == id);
        if tracks_origin
            && focused_here
            && self.focused_item_kind() == Some(sfmtool_core::bench::ItemKind::Measurement)
        {
            let origin = self.focused_measurement_origin();
            if self.selected_measurement != origin {
                self.selected_measurement = origin;
                self.selected_endpoint = None;
            }
        }
        // A selection on a row the version landed on does not hold (one an
        // undone commit had appended) is cleared now, so a reply to the move
        // never names it.
        self.prune_measurement_selection();
        let landed = self.scene[index].history.current_version();
        let (to, text) = (landed.serial, kind.text(&left_label, &landed.label));
        {
            let _phase = step.phase("forget images");
            self.forget_images_of(id);
        }
        drop(step);
        self.action_log.record_done(
            Kind::Edit,
            started,
            version_step_text(&text, from, to),
            collector.take(),
        );
        Ok(())
    }

    /// Whether `id` has a version to step back to.
    pub(crate) fn can_undo(&self, id: ReconId) -> bool {
        self.node(id).is_some_and(|n| n.history.can_undo())
    }

    /// Whether `id` has a version to step forward to.
    pub(crate) fn can_redo(&self, id: ReconId) -> bool {
        self.node(id).is_some_and(|n| n.history.can_redo())
    }

    /// Follow the selected point through the step that produced the version now
    /// at `id`'s cursor: a surviving point keeps its place, a deleted one
    /// clears the selection.
    pub(crate) fn follow_selection_forward(&mut self, id: ReconId) {
        let Some(point) = self.selected_point.filter(|p| p.recon == id) else {
            return;
        };
        let Some(node) = self.node(id) else { return };
        let moved = match node.history.map_into_cursor() {
            Some(map) => map.forward(point.point),
            None => Some(point.point),
        };
        self.selected_point = moved.map(|index| PointRef::new(id, index as usize));
    }

    /// Follow the selected point back through the step `undone` was made by.
    fn follow_selection_backward(&mut self, id: ReconId, undone: crate::document::VersionSerial) {
        let Some(point) = self.selected_point.filter(|p| p.recon == id) else {
            return;
        };
        let Some(node) = self.node(id) else { return };
        let parent = node.history.current_version().serial;
        let moved = match node.history.map_between(parent, undone) {
            Some(map) => map.inverse(point.point),
            None => Some(point.point),
        };
        self.selected_point = moved.map(|index| PointRef::new(id, index as usize));
    }

    /// Where a **background** step's photographs are to come from: the path
    /// of each image `needed` names, and the photograph cache to ask for them.
    ///
    /// Nothing is decoded and nothing is read here, which is the point: this
    /// runs on the GUI thread and [`ViewSources::decode`] runs on the worker.
    pub(crate) fn view_sources_for(
        &self,
        id: ReconId,
        needed: &[usize],
    ) -> Result<ViewSources, String> {
        let node = self.node(id).ok_or_else(|| NOT_LOADED.to_string())?;
        let recon = node.recon();
        let mut cameras = Vec::with_capacity(recon.image_count());
        let mut poses = Vec::with_capacity(recon.image_count());
        let mut paths = Vec::with_capacity(recon.image_count());
        for (i, im) in recon.image_set.images.iter().enumerate() {
            cameras.push(recon.image_set.image_intrinsics(i).into_owned());
            let q = im.quaternion_wxyz;
            poses.push(RigidTransform::from_wxyz_translation(
                [q.w, q.i, q.j, q.k],
                [
                    im.translation_xyz.x,
                    im.translation_xyz.y,
                    im.translation_xyz.z,
                ],
            ));
            paths.push(
                needed
                    .contains(&i)
                    .then(|| (recon.workspace_dir.join(&im.name), im.name.clone())),
            );
        }
        Ok(ViewSources {
            cameras,
            poses,
            paths,
            photographs: Arc::clone(&self.photographs),
        })
    }

    /// Drop everything this state holds that is keyed by an image of `id`.
    ///
    /// What a bulk edit owes: it renumbers the image set, so a cached set of
    /// SIFT features would silently become a statement about a different
    /// image. The photographs stay: [`AppState::photographs`] is keyed by path,
    /// which a renumbering does not change. The panels' own texture caches are
    /// dropped by the caller, which is where they are reachable. Hover goes
    /// with them -- it is a statement about where a pointer was over a value
    /// that has just been replaced.
    ///
    /// The image **selection** is not dropped here. A cursor move carries it
    /// across with [`AppState::selected_image_name`] and
    /// [`AppState::follow_image_selection`], which is what keeps a run of bench
    /// steps from emptying the Image Detail panel between them.
    fn forget_images_of(&mut self, id: ReconId) {
        self.sift_cache.retain(|image, _| image.recon != id);
        self.hovered_image = self.hovered_image.filter(|i| i.recon != id);
        self.hovered_point = self.hovered_point.filter(|p| p.recon != id);
    }

    /// The `.sfmr` name of the image selected in `id`, read **before** a cursor
    /// move.
    ///
    /// A name rather than an index, for the reason the wire addresses images by
    /// one: an index is a coordinate in a particular version's image set, and
    /// a move that crosses a `delete_camera_image` crosses a renumbering of
    /// that image set. The name is what the two versions agree on.
    fn selected_image_name(&self, id: ReconId) -> Option<String> {
        let image = self.selected_image.filter(|i| i.recon == id)?;
        let node = self.node(id)?;
        node.recon()
            .image_set
            .images
            .get(image.index())
            .map(|image| image.name.clone())
    }

    /// Put the image selection back on the photograph `name` names in the
    /// version now at `id`'s cursor, and re-derive the lens from it.
    ///
    /// The other half of a cursor move's selection follow: the point half is
    /// [`AppState::follow_selection_forward`], and this is the image half.
    /// Undo, redo and a jump are steps through a node's *history* and not
    /// statements about what the person is looking at, so the photograph on
    /// screen stays on screen -- which for a bench step, an adjustment or a
    /// point edit is every time, none of them touching the image set. Only a
    /// move across a `delete_camera_image` can take the image away, and then
    /// the selection clears because there is nothing left to show.
    ///
    /// Written to the fields rather than through [`AppState::select_image`]:
    /// the photograph did not change, so a "Selected image" row in the Action
    /// Log would be a second event where there was one.
    fn follow_image_selection(&mut self, id: ReconId, name: Option<&str>) {
        let index = name.and_then(|name| {
            let node = self.node(id)?;
            node.recon()
                .image_set
                .images
                .iter()
                .position(|image| image.name == name)
        });
        let Some(index) = index else {
            self.selected_image = self.selected_image.filter(|i| i.recon != id);
            // An intrinsics record has no name to be followed by, so what
            // carries a lens selected on its own is its index still being one
            // the version at the cursor has.
            let cameras = self
                .node(id)
                .map(|node| node.recon().image_set.cameras.len())
                .unwrap_or(0);
            self.selected_camera = self
                .selected_camera
                .filter(|camera| camera.recon != id || camera.index() < cameras);
            return;
        };
        let image = ImageRef::new(id, index);
        self.selected_image = Some(image);
        self.selected_camera = self.camera_of(image);
    }
}

/// Which of the three cursor moves [`AppState::move_cursor`] is walking, for
/// the name of its phase and the words of its Action Log entry.
#[derive(Clone, Copy)]
enum CursorMove {
    Undo,
    Redo,
    GoTo,
}

impl CursorMove {
    /// The name of the phase the move's stages nest under.
    fn phase(self) -> &'static str {
        match self {
            CursorMove::Undo => "undo",
            CursorMove::Redo => "redo",
            CursorMove::GoTo => "go to",
        }
    }

    /// The entry's text before its serials. An undo names the version it
    /// left, so the log says what was undone rather than what is now showing;
    /// a redo and a jump name the version they landed on.
    fn text(self, left: &str, landed: &str) -> String {
        match self {
            CursorMove::Undo => format!("Undo: {left}"),
            CursorMove::Redo => format!("Redo: {landed}"),
            CursorMove::GoTo => format!("Go to: {landed}"),
        }
    }
}

/// The patch radius offered when a node says nothing about what one should be:
/// no patch frames, or none whose projection is readable. Eight pixels is the
/// order of a SIFT keypoint's own support at the scales these captures are
/// detected at, which is the size a hand-placed point is usually after.
const FALLBACK_PATCH_RADIUS_PX: f32 = 8.0;

/// How many observations the median is taken over before the walk stops. A
/// median of a few hundred samples is the same number as a median of a million,
/// and the walk runs while a menu is open.
const RADIUS_SAMPLE_CAP: usize = 512;

/// The median pixel radius of the patches `edited`'s observations project to,
/// over one image or over every image, or `None` when none of them projects.
///
/// The radius of one observation is the mean of its projected affine shape's
/// two axis lengths, which is the ellipse the Image Detail panel draws around
/// that keypoint: what the prompt offers is the size of the patches already on
/// screen beside the click.
fn median_projected_radius(edited: &EditedReconstruction, image: Option<usize>) -> Option<f32> {
    let mut radii: Vec<f64> = Vec::new();
    'points: for index in edited.live_indexes() {
        let Some(view) = edited.point(index) else {
            continue;
        };
        for (k, obs) in view.observations().iter().enumerate() {
            let at = obs.image_index as usize;
            if image.is_some_and(|wanted| wanted != at) {
                continue;
            }
            let Some(keypoint) = view.keypoint_xy(k) else {
                continue;
            };
            let Some(shape) = edited.observation_affine_shape(index, at, keypoint) else {
                continue;
            };
            let u = f64::from(shape[0][0]).hypot(f64::from(shape[1][0]));
            let v = f64::from(shape[0][1]).hypot(f64::from(shape[1][1]));
            let radius = 0.5 * (u + v);
            if radius.is_finite() && radius > 0.0 {
                radii.push(radius);
            }
            if radii.len() >= RADIUS_SAMPLE_CAP {
                break 'points;
            }
        }
    }
    if radii.is_empty() {
        return None;
    }
    Some(sfmtool_core::numeric::median_in_place(&mut radii) as f32)
}

/// The serial of the version `serial` was made from, for the log entry.
pub(crate) fn version_before(
    node: &crate::scene::SceneNode,
    serial: crate::document::VersionSerial,
) -> crate::document::VersionSerial {
    let versions = node.history.versions();
    let position = versions
        .iter()
        .position(|v| v.serial == serial)
        .expect("the version was just pushed");
    versions[position.saturating_sub(1)].serial
}
