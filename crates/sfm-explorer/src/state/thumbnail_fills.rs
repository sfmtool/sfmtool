// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Filling in the display thumbnail rows that await a mipmap.
//!
//! An open gives an out-of-core photograph whose mipmap is not current the
//! grey placeholder row and puts the photograph on *Build mipmaps*' list
//! ([`crate::display_thumbnails`], [`super::build_mipmaps`]). Each photograph
//! a run of that task answers, made or not, is recorded on its list;
//! [`AppState::drive_thumbnail_fills`], once a frame, takes them, starts one
//! read on the rayon pool for each photograph a node's row awaits
//! ([`filled_row`]: its coarsest mip level file, or a whole decode when its
//! mipmap is still not current), and gives each node whose row awaits a
//! landed photograph a display column with the row filled in. The GUI thread
//! reads no photograph, and nothing here makes a mipmap or queues one.
//!
//! It also gives a node a row for each image name a version gained that its
//! display column was not built for, as *Add Images* leaves a node whose file
//! carries no thumbnails: read on the same pool, from the image's `.sift`
//! thumbnail or its photograph, and appended to the column when it lands.
//!
//! The node's column is the only thing that changes: no version is pushed,
//! the value is untouched, and nothing filled in reaches a save. A row whose
//! node was closed before its read landed is dropped. See
//! `specs/gui/multi-panel-image-browser.md` § "Thumbnail loading".

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};

use ndarray::Array3;
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::thumbnail::{display_thumbnail_row, NotCurrentMipmap};
use sfmtool_core::{SfmrReconstruction, THUMBNAIL_SIZE};

use super::build_mipmaps::lock;
use super::AppState;
use crate::display_thumbnails::filled_row;
use crate::scene::ReconId;

#[cfg(test)]
mod tests;

/// Filled rows, each with the photograph it is the row of.
type Rows = Vec<(PathBuf, Arc<Array3<u8>>)>;

/// The rows landed from the reads on the rayon pool.
type Landed = Arc<Mutex<Rows>>;

/// Rows read for image names a node's display column was not built for, each
/// with its node and its name.
type AddedRows = Arc<Mutex<Vec<(ReconId, String, Arc<Array3<u8>>)>>>;

/// The reads of awaited rows the viewer has started and the rows they have
/// brought back.
#[derive(Default)]
pub(crate) struct ThumbnailFills {
    /// The photographs a read is running for, so one answered again while
    /// its read runs is not read twice.
    in_flight: HashSet<PathBuf>,
    /// The rows the reads brought back that no frame has given a node yet.
    landed: Landed,
    /// The image names a read of a row runs for, by node: names a version
    /// gained that the node's display column was not built for. An entry is
    /// removed when its row lands, or by the next drive once its node has
    /// closed, since a row that lands for a closed node is dropped and
    /// removes nothing.
    names_in_flight: HashSet<(ReconId, String)>,
    /// The rows those reads brought back that no frame has given a node yet.
    added: AddedRows,
    /// Per node, the base whose image names were last looked for in its
    /// display column, so the names are looked for once a base.
    ///
    /// The entry holds a `Weak` to the base and is compared by pointer. A bare
    /// address could name a base already freed, and the allocator could put a
    /// new base at that address, which would then read as checked. A `Weak`
    /// keeps the allocation, so no other base can be placed at its address
    /// while the entry names it, but not the reconstruction's arrays, which
    /// an `Arc` would keep alive after an undo history let the base go. A
    /// closed node's entry is dropped by the next drive.
    names_checked: HashMap<ReconId, Weak<SfmrReconstruction>>,
}

impl AppState {
    /// Start a read for each photograph *Build mipmaps* has answered whose
    /// row a node awaits, and give each node whose row awaits a photograph
    /// whose read has landed a display column with that row filled in.
    ///
    /// And give a node a row for each image name of its value its display
    /// column lacks ([`Self::drive_added_rows`]).
    ///
    /// Called once a frame. Returns whether a node's column changed, which
    /// the next frame has to draw. A read calls the viewer's wake as it
    /// lands, so an idle viewer draws its row.
    pub(crate) fn drive_thumbnail_fills(&mut self) -> bool {
        let added = self.drive_added_rows();
        self.drive_awaited_rows() || added
    }

    /// Start a read for each image of a node's value whose name its display
    /// column was not built for, as *Add Images* leaves a node whose file
    /// carries no thumbnails, and give each node whose reads have landed a
    /// column with those rows appended ([`DisplayThumbnails::with_names`]).
    ///
    /// A row is the image's verified `.sift` thumbnail, else its photograph,
    /// else the grey placeholder ([`display_thumbnail_row`]), read on the rayon
    /// pool. Where the open leaves an out-of-core photograph whose mipmap is not
    /// current as the placeholder until *Build mipmaps* answers it, this decodes
    /// the one added photograph whole ([`NotCurrentMipmap::DecodeOriginal`]).
    /// A node whose value carries its own thumbnail column needs none: a panel
    /// falls back to that column for a name the display column lacks
    /// ([`crate::display_thumbnails::row_for`]). The names are looked for once
    /// for each base a node holds.
    ///
    /// [`DisplayThumbnails::with_names`]: crate::display_thumbnails::DisplayThumbnails::with_names
    fn drive_added_rows(&mut self) -> bool {
        let scene = &self.scene;
        let in_scene = |id: &ReconId| scene.iter().any(|node| node.id == *id);
        self.thumbnail_fills
            .names_checked
            .retain(|id, _| in_scene(id));
        self.thumbnail_fills
            .names_in_flight
            .retain(|(id, _)| in_scene(id));
        for node in &self.scene {
            let base = &node.edited().base;
            if self
                .thumbnail_fills
                .names_checked
                .get(&node.id)
                .is_some_and(|checked| std::ptr::eq(checked.as_ptr(), Arc::as_ptr(base)))
            {
                continue;
            }
            self.thumbnail_fills
                .names_checked
                .insert(node.id, Arc::downgrade(base));
            let Some(display) = &node.display_thumbnails else {
                continue;
            };
            if base.image_set.thumbnails_y_x_rgb.is_some() {
                continue;
            }
            for (index, image) in base.image_set.images.iter().enumerate() {
                let key = (node.id, image.name.clone());
                if display.has_name(&image.name)
                    || !self.thumbnail_fills.names_in_flight.insert(key.clone())
                {
                    continue;
                }
                let recon = Arc::clone(base);
                let cache = Arc::clone(&self.photographs);
                let added = Arc::clone(&self.thumbnail_fills.added);
                let wake = self.wake.clone();
                self.photograph_requests.spawn(move || {
                    let pixels = display_thumbnail_row(
                        &recon,
                        index,
                        &cache,
                        NotCurrentMipmap::DecodeOriginal,
                        &Progress::none(),
                    )
                    .map(|(pixels, _)| pixels)
                    .unwrap_or_else(|_| {
                        vec![
                            crate::display_thumbnails::PLACEHOLDER_GREY;
                            THUMBNAIL_SIZE * THUMBNAIL_SIZE * 3
                        ]
                    });
                    let row = Array3::from_shape_vec((THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3), pixels)
                        .expect("one THUMBNAIL_SIZE x THUMBNAIL_SIZE x 3 row");
                    added.lock().unwrap_or_else(|e| e.into_inner()).push((
                        key.0,
                        key.1,
                        Arc::new(row),
                    ));
                    if let Some(wake) = wake {
                        wake();
                    }
                });
            }
        }

        let landed = std::mem::take(
            &mut *self
                .thumbnail_fills
                .added
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        if landed.is_empty() {
            return false;
        }
        let mut changed = false;
        for node in &mut self.scene {
            let rows: Vec<(String, Arc<Array3<u8>>)> = landed
                .iter()
                .filter(|(id, _, _)| *id == node.id)
                .map(|(_, name, row)| (name.clone(), Arc::clone(row)))
                .collect();
            for (name, _) in &rows {
                self.thumbnail_fills
                    .names_in_flight
                    .remove(&(node.id, name.clone()));
            }
            let Some(display) = &node.display_thumbnails else {
                continue;
            };
            if let Some(grown) = display.with_names(&rows) {
                node.display_thumbnails = Some(Arc::new(grown));
                changed = true;
            }
        }
        changed
    }

    /// The fills of rows awaiting a mipmap, as [`Self::drive_thumbnail_fills`]
    /// describes them.
    fn drive_awaited_rows(&mut self) -> bool {
        let answered = lock(&self.photograph_requests.mipmaps).take_answered();
        for path in answered {
            let awaited = self.scene.iter().any(|node| {
                node.display_thumbnails
                    .as_ref()
                    .is_some_and(|display| display.awaits(&path))
            });
            if !awaited || !self.thumbnail_fills.in_flight.insert(path.clone()) {
                continue;
            }
            let cache = Arc::clone(&self.photographs);
            let landed = Arc::clone(&self.thumbnail_fills.landed);
            let wake = self.wake.clone();
            self.photograph_requests.spawn(move || {
                let row = filled_row(&path, &cache);
                lock_landed(&landed).push((path, row));
                if let Some(wake) = wake {
                    wake();
                }
            });
        }

        let landed = std::mem::take(&mut *lock_landed(&self.thumbnail_fills.landed));
        if landed.is_empty() {
            return false;
        }
        for (path, _) in &landed {
            self.thumbnail_fills.in_flight.remove(path);
        }
        let mut changed = false;
        for node in &mut self.scene {
            let Some(display) = &node.display_thumbnails else {
                continue;
            };
            if let Some(filled) = display.with_rows(&landed) {
                node.display_thumbnails = Some(Arc::new(filled));
                changed = true;
            }
        }
        changed
    }
}

/// Lock `landed`, ignoring a poison: nothing panics while it is held.
fn lock_landed(landed: &Mutex<Rows>) -> std::sync::MutexGuard<'_, Rows> {
    landed.lock().unwrap_or_else(|e| e.into_inner())
}
