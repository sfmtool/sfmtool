// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What the Bundle Adjust edit says about the adjustment in passes: how the
//! passes ended, at what noise level, and what they set aside, in the indexes
//! a person editing the reconstruction can act on.
//!
//! See `specs/gui/edits/bundle-adjust.md` § "The Action Log". The core
//! function reports its lists in the indexes of the value it was handed
//! (`BundleAdjustPasses`). The viewer's node holds that value only when its
//! overlay was empty, and the version the edit pushes holds fewer points, so
//! the lists are carried over here: an image keeps its index, a point that
//! survives is named by its index in the version the edit pushes, and a point
//! set aside, which the edit deletes, by its index in the version before.

use sfmtool_core::geometry::PassesEnd;
use sfmtool_core::reconstruction::bundle_adjust::BundleAdjustPasses;
use sfmtool_core::{RowMap, SfmrReconstruction};

use super::refit_all_points::counted;

/// How many images the Action Log entry's own text names in each of its image
/// lists before it says how many more there are. The breakdown's rows carry
/// up to [`LISTED`].
const NAMED: usize = 3;

/// How many items one row of the breakdown lists before it says how many
/// more there are. The wire carries every one.
const LISTED: usize = 50;

/// The passes' outcome, in the viewer's indexes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AdjustedPasses {
    /// Whether the decision steps ran between solves
    /// ([`crate::bundle_adjust_prompt::passes_options`]).
    pub(crate) decision_steps: bool,
    /// The noise level at the state written back, px, or `None` where none
    /// was measured.
    pub(crate) sigma_px: Option<f64>,
    /// How the passes ended.
    pub(crate) end: PassesEnd,
    /// How many passes ran.
    pub(crate) passes: usize,
    /// The observations still set aside, each as its image and its point's
    /// index in the version the edit pushes, `None` where the point is one
    /// the edit deleted. In the order of the input's track rows.
    pub(crate) set_aside_observations: Vec<(usize, Option<u32>)>,
    /// The points still set aside, which the edit deletes, by their index in
    /// the version before it, ascending.
    pub(crate) set_aside_points: Vec<u32>,
    /// The images classed stuck when the passes ended.
    pub(crate) stuck: Vec<usize>,
    /// The images classed unconstrained when the passes ended.
    pub(crate) unconstrained: Vec<usize>,
}

impl AdjustedPasses {
    /// `passes` carried into the viewer's indexes. `source` is the value the
    /// core function was handed, `materialised` the map from the version
    /// before to it where that version's overlay was folded in (`None` where
    /// the version's base was handed over as it is), and `scan` the map from
    /// `source` to the value the edit pushes.
    pub(crate) fn of(
        passes: &BundleAdjustPasses,
        decision_steps: bool,
        source: &SfmrReconstruction,
        materialised: Option<&RowMap>,
        scan: &RowMap,
    ) -> Self {
        let tracks = &source.point_set.tracks;
        let set_aside_observations = passes
            .set_aside
            .iter()
            .filter_map(|&row| tracks.get(row))
            .map(|obs| (obs.image_index as usize, scan.forward(obs.point_index)))
            .collect();
        let mut set_aside_points: Vec<u32> = passes
            .points_set_aside
            .iter()
            .filter_map(|&p| {
                let p = u32::try_from(p).ok()?;
                match materialised {
                    Some(map) => map.inverse(p),
                    None => Some(p),
                }
            })
            .collect();
        set_aside_points.sort_unstable();
        Self {
            decision_steps,
            sigma_px: passes.sigma_px,
            end: passes.end,
            passes: passes.passes.len(),
            set_aside_observations,
            set_aside_points,
            stuck: passes.stuck.clone(),
            unconstrained: passes.unconstrained.clone(),
        }
    }

    /// The Action Log entry's clause for the passes: how they ended, at what
    /// noise level, and what they left set aside, stuck or unconstrained.
    ///
    /// With the decision steps on, `, settled after 3 passes at a noise level
    /// of 0.142 px`, or `, 8 passes without settling, at a noise level of
    /// 0.142 px` where they stopped at the pass limit; with them off, `, one
    /// solve over every observation at a noise level of 0.142 px`. Then each
    /// count that is not zero: `: 37 observations set aside, 4 points set
    /// aside, 1 image stuck (IMG_0042.jpg), 5 images unconstrained (a.jpg,
    /// b.jpg, c.jpg and 2 more)`, the images named by `name`.
    pub(crate) fn clause(&self, name: impl Fn(usize) -> String) -> String {
        let noise = self
            .sigma_px
            .map_or(String::new(), |s| format!(" at a noise level of {s:.3} px"));
        let mut text = if !self.decision_steps {
            format!(", one solve over every observation{noise}")
        } else {
            match self.end {
                PassesEnd::Settled => format!(
                    ", settled after {}{noise}",
                    counted(self.passes, "pass", "passes")
                ),
                PassesEnd::PassLimit => format!(
                    ", {} without settling,{noise}",
                    counted(self.passes, "pass", "passes")
                ),
                PassesEnd::Stopped => format!(
                    ", stopped after {}{noise}",
                    counted(self.passes, "pass", "passes")
                ),
                PassesEnd::Degenerate => format!(
                    ", degenerate after {}{noise}",
                    counted(self.passes, "pass", "passes")
                ),
            }
        };
        // A pass limit with no noise level ends on the comma it would follow.
        if text.ends_with(',') {
            text.pop();
        }
        let images = |list: &[usize], what: &str| {
            (!list.is_empty()).then(|| {
                format!(
                    "{} {what} ({})",
                    counted(list.len(), "image", "images"),
                    named(list, &name, NAMED)
                )
            })
        };
        let parts: Vec<String> = [
            (!self.set_aside_observations.is_empty()).then(|| {
                format!(
                    "{} set aside",
                    counted(
                        self.set_aside_observations.len(),
                        "observation",
                        "observations"
                    )
                )
            }),
            (!self.set_aside_points.is_empty()).then(|| {
                format!(
                    "{} set aside",
                    counted(self.set_aside_points.len(), "point", "points")
                )
            }),
            images(&self.stuck, "stuck"),
            images(&self.unconstrained, "unconstrained"),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !parts.is_empty() {
            text.push_str(&format!(": {}", parts.join(", ")));
        }
        text
    }

    /// The rows the edit adds to its Action Log entry's breakdown, one per
    /// list that is not empty, each listing up to [`LISTED`] items:
    ///
    /// - `stuck images: IMG_0042.jpg, IMG_0043.jpg`
    /// - `unconstrained images: IMG_0001.jpg`
    /// - `observations set aside, by image and point after the adjustment:
    ///   IMG_0003.jpg 17, 25; IMG_0042.jpg 3`, grouped by image in image
    ///   order, with `; 2 of deleted points` after them where some
    ///   observation's point was deleted
    /// - `points set aside and deleted, by index before the adjustment: 12,
    ///   40, 97`
    ///
    /// Each row is one line, cut to the panel's width and shown whole on
    /// hover, as every row of the breakdown is. A person opens an image by
    /// its name in the Scene panel and a point by its index with Go to Point.
    pub(crate) fn rows(&self, name: impl Fn(usize) -> String) -> Vec<String> {
        let mut rows = Vec::new();
        if !self.stuck.is_empty() {
            rows.push(format!(
                "stuck images: {}",
                named(&self.stuck, &name, LISTED)
            ));
        }
        if !self.unconstrained.is_empty() {
            rows.push(format!(
                "unconstrained images: {}",
                named(&self.unconstrained, &name, LISTED)
            ));
        }
        if !self.set_aside_observations.is_empty() {
            let mut by_image: std::collections::BTreeMap<usize, Vec<u32>> = Default::default();
            let mut of_deleted = 0;
            for &(image, point) in &self.set_aside_observations {
                match point {
                    Some(point) => by_image.entry(image).or_default().push(point),
                    None => of_deleted += 1,
                }
            }
            let mut shown = 0;
            let mut groups = Vec::new();
            for (image, mut points) in by_image {
                if shown >= LISTED {
                    break;
                }
                points.sort_unstable();
                points.truncate(LISTED - shown);
                shown += points.len();
                let points: Vec<String> = points.iter().map(u32::to_string).collect();
                groups.push(format!("{} {}", name(image), points.join(", ")));
            }
            let kept = self.set_aside_observations.len() - of_deleted;
            let mut text = format!(
                "observations set aside, by image and point after the adjustment: {}",
                groups.join("; ")
            );
            if kept > shown {
                text.push_str(&format!(" and {} more", kept - shown));
            }
            if of_deleted > 0 {
                text.push_str(&format!("; {of_deleted} of deleted points"));
            }
            rows.push(text);
        }
        if !self.set_aside_points.is_empty() {
            let shown: Vec<String> = self
                .set_aside_points
                .iter()
                .take(LISTED)
                .map(u32::to_string)
                .collect();
            let mut text = format!(
                "points set aside and deleted, by index before the adjustment: {}",
                shown.join(", ")
            );
            if self.set_aside_points.len() > LISTED {
                text.push_str(&format!(
                    " and {} more",
                    self.set_aside_points.len() - LISTED
                ));
            }
            rows.push(text);
        }
        rows
    }

    /// How the passes ended, as the wire writes it: `settled`, `pass_limit`,
    /// `stopped` or `degenerate`.
    #[cfg(any(test, feature = "mcp"))]
    pub(crate) fn end_name(&self) -> &'static str {
        match self.end {
            PassesEnd::Settled => "settled",
            PassesEnd::PassLimit => "pass_limit",
            PassesEnd::Stopped => "stopped",
            PassesEnd::Degenerate => "degenerate",
        }
    }
}

/// The first `shown` of `images` by name, and how many more there are.
fn named(images: &[usize], name: &impl Fn(usize) -> String, shown: usize) -> String {
    let names: Vec<String> = images.iter().take(shown).map(|&i| name(i)).collect();
    let mut text = names.join(", ");
    if images.len() > shown {
        text.push_str(&format!(" and {} more", images.len() - shown));
    }
    text
}

#[cfg(test)]
mod tests;
