// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Go to Point: type or paste a point index — or a whole `pt3d_<hash>_<index>`
//! id — and land on that point.
//!
//! See `specs/gui/goto-point.md`. Every other way to reach a 3D point in
//! this viewer is a *click*: on a splat in the 3D viewport, on a feature in the
//! Image Detail overlay, on a row of the Scene panel. That leaves no way back
//! in from the outside — from a Point ID copied into a notes file, a constraints
//! table or a CLI run — which is exactly what the ID format exists for. This
//! module is that way back in.
//!
//! The parse ([`PointQuery`]) and the scene lookup ([`resolve_point_query`])
//! are plain functions over the scene slice, so the interesting behaviour is
//! testable without a frame; [`GotoPointDialog`] is the thin egui shell that
//! collects the text and reports the [`PointRef`] it resolved to.

use crate::scene::{node_by_id, selected_node, PointRef, ReconId, SceneNode};

/// The keyboard shortcut that opens the dialog: Ctrl+G, or Cmd+G on macOS.
///
/// `COMMAND` rather than `CTRL` so it follows the platform's own convention,
/// the same way egui's own built-in shortcuts do.
pub(crate) const SHORTCUT: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::G);

/// What the user typed, once it has been recognized as a point reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PointQuery {
    /// A bare index, which names a point but not a file — so it resolves
    /// against whichever reconstruction is currently selected.
    Index(usize),
    /// A full `pt3d_<hash>_<index>` id: the hash names the content, so this
    /// resolves on its own and may *change* the selected reconstruction.
    Qualified {
        /// The hash as typed, lowercased. Usually the 8 characters a displayed
        /// Point ID carries, but any prefix of a `content_xxh128` is accepted.
        hash: String,
        index: usize,
    },
}

/// Recognize `input` as a point index or a full Point ID.
///
/// Tolerates surrounding whitespace, a leading `#` (the Image Detail tooltip
/// prints `Point3D #12345`, and that `#12345` is a natural thing to retype) and
/// a Point ID in any case. Anything else is rejected with a message that shows
/// both accepted shapes rather than trying to guess what was meant.
pub(crate) fn parse_point_query(input: &str) -> Result<PointQuery, String> {
    let text = input.trim();
    let bare = text.strip_prefix('#').unwrap_or(text).trim();

    if !bare.is_empty() && bare.bytes().all(|b| b.is_ascii_digit()) {
        return bare
            .parse::<usize>()
            .map(PointQuery::Index)
            .map_err(|_| format!("Point index {bare} is too large."));
    }

    // `splitn(3, '_')` rather than a full split: only the first two separators
    // are structural, and a trailing part that is not a number is caught below
    // as "not a number" rather than silently ignored.
    let mut parts = text.splitn(3, '_');
    if let (Some(prefix), Some(hash), Some(index)) = (parts.next(), parts.next(), parts.next()) {
        if prefix.eq_ignore_ascii_case("pt3d") {
            if hash.is_empty() || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!(
                    "{hash:?} is not a reconstruction hash — expected hex digits, as in \
                     pt3d_a1b2c3d4_12345."
                ));
            }
            let Ok(index) = index.parse::<usize>() else {
                return Err(format!(
                    "{index:?} is not a point index — expected a number, as in \
                     pt3d_a1b2c3d4_12345."
                ));
            };
            return Ok(PointQuery::Qualified {
                hash: hash.to_ascii_lowercase(),
                index,
            });
        }
    }

    Err(format!(
        "{text:?} is not a point index or ID. Expected 12345 or pt3d_a1b2c3d4_12345."
    ))
}

/// Find the point `query` names among the loaded reconstructions.
///
/// A bare index resolves against `selected`; a qualified id resolves against
/// whichever loaded node carries that content hash, which is what lets a pasted
/// ID select a *different* reconstruction than the one in front of you.
///
/// The index is checked here rather than left to the panels: a selection that
/// names no point of its own reconstruction would show as an empty Track View
/// with nothing to say why. The check is **against the version's own
/// index space** and not against its point count -- a deletion leaves the
/// indexes above it where they were and a replacement hands out one past the
/// end, so a live point's index can sit above that count and an index below it
/// can name nothing. What is refused is an index that names no live point.
pub(crate) fn resolve_point_query(
    scene: &[SceneNode],
    selected: Option<ReconId>,
    query: &PointQuery,
) -> Result<PointRef, String> {
    let (hash, index) = match query {
        // A bare index is a coordinate in the value on screen, not an id, so it
        // is used as it stands against the selected node.
        PointQuery::Index(index) => {
            let node = selected_node(scene, selected).ok_or_else(|| {
                "No reconstruction is loaded — use File ▸ Open first.".to_string()
            })?;
            let live = u32::try_from(*index)
                .ok()
                .is_some_and(|i| node.edited().point(i).is_some());
            if !live {
                return Err(format!(
                    "{} has no point {index} — that index names no live point.",
                    node.label
                ));
            }
            return Ok(PointRef::new(node.id, *index));
        }
        PointQuery::Qualified { hash, index } => (hash, *index),
    };

    let node = find_by_hash(scene, selected, hash).ok_or_else(|| {
        let searched = searched_labels(scene);
        format!(
            "No loaded reconstruction has content hash {hash} — searched {searched}; open the \
             .sfmr file this ID came from."
        )
    })?;

    let index = u32::try_from(index).map_err(|_| format!("Point index {index} is too large."))?;
    let index = crate::point_ids::resolve(node, hash, index)?;
    Ok(PointRef::new(node.id, index as usize))
}

/// The loaded node the id belongs to: the selected one when it matches, and
/// otherwise the first that does, in scene order.
///
/// Several nodes can match a hash: the same file opened from two paths has been
/// the same content, and so has a node that materialised its way to it. An id
/// names a point by its content and its row there, which is the same point in
/// every node that holds that content, so any match is a correct answer — the
/// selection only keeps it where the user is already looking instead of jumping
/// them elsewhere for no visible reason.
fn find_by_hash<'a>(
    scene: &'a [SceneNode],
    selected: Option<ReconId>,
    hash: &str,
) -> Option<&'a SceneNode> {
    let matches = |node: &&SceneNode| crate::point_ids::holds_hash(node, hash);
    selected
        .and_then(|id| node_by_id(scene, id))
        .filter(matches)
        .or_else(|| scene.iter().find(matches))
}

/// What a miss says it looked through, so the answer names the search rather
/// than only its result.
fn searched_labels(scene: &[SceneNode]) -> String {
    if scene.is_empty() {
        return "no loaded reconstructions".to_string();
    }
    let labels: Vec<&str> = scene.iter().map(|node| node.label.as_str()).collect();
    format!("{} ({})", plural(scene.len()), labels.join(", "))
}

/// `1 reconstruction`, `3 reconstructions`.
fn plural(count: usize) -> String {
    match count {
        1 => "1 reconstruction".to_string(),
        n => format!("{n} reconstructions"),
    }
}

/// The Point ID of the current selection, as Track View's header displays it
/// — what the dialog opens prefilled with.
///
/// `None` when nothing is selected, or when the selection has gone stale
/// against a different reconstruction; prefilling an ID that no longer resolves
/// would hand the user a query that fails the moment they press Enter.
pub(crate) fn selected_point_id(
    scene: &[SceneNode],
    selected_point: Option<PointRef>,
) -> Option<String> {
    let point = selected_point?;
    let node = node_by_id(scene, point.recon)?;
    let index = u32::try_from(point.index()).ok()?;
    node.edited().point(index)?;
    crate::point_ids::mint(node, index)
}

/// The modal that collects the text.
///
/// Opened from `Go ▸ Go to Point…`, from the shortcut, or from Track View's
/// own button; it stays open on a bad query so the message sits right
/// under the text that caused it and can be corrected in place.
#[derive(Default)]
pub(crate) struct GotoPointDialog {
    /// Whether the window is showing.
    open: bool,
    /// The text field's contents. Replaced on open by the selected point's ID
    /// when there is one, and otherwise carried over so a mistyped index can be
    /// corrected rather than retyped.
    input: String,
    /// What went wrong with the last submission, cleared on the next one.
    error: Option<String>,
    /// Set when the dialog opens, consumed by the first frame that draws the
    /// text field — which is the frame that can actually focus it.
    focus_pending: bool,
    /// Set alongside `focus_pending` on a fresh open: the field's whole contents
    /// should be selected once it exists. Separate from `focus_pending` because
    /// re-focusing after a failed submission must *not* re-select — that would
    /// destroy the correction the user is about to type into.
    select_all_pending: bool,
}

impl GotoPointDialog {
    /// Show the dialog, ready for typing, prefilled with `prefill` when there is
    /// one — the selected point's ID, in practice.
    ///
    /// Opening replaces the field's contents and selects them, so the first
    /// keystroke or paste *overwrites* rather than appending to a leftover
    /// query, and Ctrl+C copies the current point's ID without a trip to the
    /// panel header. Re-opening an already-open dialog only re-focuses: the
    /// text there may be half-typed, and the menu item racing the shortcut must
    /// not throw it away.
    pub(crate) fn open(&mut self, prefill: Option<String>) {
        if !self.open {
            if let Some(text) = prefill {
                self.input = text;
            }
            self.select_all_pending = true;
        }
        self.open = true;
        self.error = None;
        self.focus_pending = true;
    }

    /// Whether the dialog is up.
    pub(crate) fn is_open(&self) -> bool {
        self.open
    }

    fn close(&mut self) {
        self.open = false;
        self.error = None;
        self.focus_pending = false;
        self.select_all_pending = false;
    }

    /// Draw one frame of the dialog, returning the point to select when the
    /// user submits a query that resolves.
    ///
    /// Returning the [`PointRef`] rather than applying it keeps this free of
    /// `AppState`: the caller owns what "go there" means (select the point,
    /// and raise Track View so the result is visible).
    pub(crate) fn show(
        &mut self,
        ctx: &egui::Context,
        scene: &[SceneNode],
        selected: Option<ReconId>,
    ) -> Option<PointRef> {
        if !self.open {
            return None;
        }

        let mut still_open = true;
        let mut submitted = false;
        let mut cancelled = false;

        egui::Window::new("Go to Point")
            .open(&mut still_open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                // The field is `labelled_by` this label, which names it for a
                // screen reader and in `get_widgets`.
                let label = ui.label("Point index, or full ID with hash:");
                // An explicit id rather than the auto-generated one, so
                // `select_all` can address the widget's stored cursor state
                // without depending on the response id matching it.
                let field_id = egui::Id::unique("goto_point_input");
                let edit = ui
                    .add(
                        egui::TextEdit::singleline(&mut self.input)
                            .id(field_id)
                            .hint_text("12345   or   pt3d_a1b2c3d4_12345")
                            .desired_width(280.0),
                    )
                    .labelled_by(label.id);
                if std::mem::take(&mut self.focus_pending) {
                    edit.request_focus();
                }
                if std::mem::take(&mut self.select_all_pending) {
                    select_all(ui.ctx(), field_id, self.input.chars().count());
                }
                // `lost_focus` rather than `has_focus`: egui reports Enter on
                // the frame the field gives focus up, and pairing the two is
                // what distinguishes submitting from clicking away.
                submitted |= edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));

                ui.label(
                    egui::RichText::new(
                        "A bare index refers to the selected reconstruction; a full ID \
                         selects the one it names.",
                    )
                    .weak()
                    .small(),
                );

                if let Some(error) = &self.error {
                    ui.add_space(4.0);
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let ready = !self.input.trim().is_empty();
                    if ui
                        .add_enabled(ready, egui::Button::new("Go"))
                        .on_disabled_hover_text("Type a point index or ID first")
                        .clicked()
                    {
                        submitted = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancelled = true;
                    }
                });

                cancelled |= ui.input(|i| i.key_pressed(egui::Key::Escape));
            });

        if !still_open || cancelled {
            self.close();
            return None;
        }
        if !submitted || self.input.trim().is_empty() {
            return None;
        }

        match parse_point_query(&self.input)
            .and_then(|query| resolve_point_query(scene, selected, &query))
        {
            Ok(point) => {
                self.close();
                Some(point)
            }
            Err(message) => {
                self.error = Some(message);
                // Enter took focus off the field to submit; put it back so the
                // correction can be typed straight away.
                self.focus_pending = true;
                None
            }
        }
    }
}

/// Select the whole contents of the text field `id` owns.
///
/// Written straight into the widget's stored [`egui::text_edit::TextEditState`]
/// because a `TextEdit` offers no "select all on focus" of its own. The store
/// lands after the widget has already run this frame, so the selection shows up
/// on the next one — which is also the first frame the field is actually
/// focused, so there is nothing to see in between.
///
/// `char_count` is in **characters**, not bytes: [`egui::text::CCursor`] indexes
/// by character, and an ID is ASCII so the two agree here — but the field will
/// happily hold a pasted line of anything.
fn select_all(ctx: &egui::Context, id: egui::Id, char_count: usize) {
    use egui::text::{CCursor, CCursorRange};

    let Some(mut state) = egui::text_edit::TextEditState::load(ctx, id) else {
        return;
    };
    state.cursor.set_char_range(Some(CCursorRange::two(
        CCursor::new(0),
        CCursor::new(char_count),
    )));
    state.store(ctx, id);
}

#[cfg(test)]
mod tests;
