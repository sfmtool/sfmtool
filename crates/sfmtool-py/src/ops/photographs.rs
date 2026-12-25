// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The photographs of a run of an op that reads them, prepared from what the
//! op declares ([`PhotographScope`]) and from what the caller gave: decoded
//! photographs, or a photograph cache to read the files through.

use std::path::PathBuf;

use pyo3::prelude::*;

use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::{Gamma, PhotographCache, PhotographCacheOptions, TiledPhotograph};
use sfmtool_core::progress::Progress;
use sfmtool_core::EditedReconstruction;
use sfmtool_ops::PhotographScope;

use crate::helpers::value_err;
use crate::patches::views::{check_image_matches_camera, resolve_pyramids, PosedViews, PyramidSet};
use crate::photographs::{get_err, read_photographs, PyPhotographCache};

/// How a run's progress is divided between reading the photographs from their
/// files and the op, as weights for [`Progress::split`]. They are even, because
/// either can take longer: the read where every file is decoded, and the op
/// where the cache holds them.
pub(super) const READ_AND_RUN: [f32; 2] = [1.0, 1.0];

/// Where a run's photographs come from.
pub(super) enum Source<'a> {
    /// The caller decoded one for every image.
    Given(PyramidSet),
    /// The files in the reconstruction's workspace, read through a cache.
    Files(Cache<'a>),
}

/// The photograph cache a run reads its files through.
pub(super) enum Cache<'a> {
    /// The caller's.
    Shared(&'a PhotographCache),
    /// One of the run's own, at the default budgets.
    Own(Box<PhotographCache>),
}

impl Cache<'_> {
    fn get(&self) -> &PhotographCache {
        match self {
            Cache::Shared(cache) => cache,
            Cache::Own(cache) => cache,
        }
    }
}

/// The source that `images` or `cache` names, the files of the workspace
/// where the caller gave neither; both together are refused. Decoded images are
/// checked against the cameras of `posed`.
pub(super) fn source<'a>(
    posed: &PosedViews,
    images: Option<&Bound<'_, PyAny>>,
    cache: Option<&'a PyPhotographCache>,
) -> PyResult<Source<'a>> {
    Ok(match (images, cache) {
        (Some(_), Some(_)) => {
            return Err(value_err(
                "give images, the decoded photographs, or cache, to read them through, not both",
            ))
        }
        (Some(images), None) => Source::Given(resolve_pyramids(posed, images)?),
        (None, Some(cache)) => Source::Files(Cache::Shared(&cache.inner)),
        (None, None) => Source::Files(Cache::Own(Box::new(PhotographCache::new(
            PhotographCacheOptions::default(),
        )))),
    })
}

/// The photographs of the images of `edited` that `scope` names, read through
/// `cache`, one entry per image in order. An image outside `scope` gets a
/// one-pixel placeholder, and its file need not exist. Each photograph read is
/// checked against its camera's size.
///
/// `progress` receives the phase `decode images`, with the count of `images`,
/// and cancelling it stops the read.
pub(super) fn read(
    edited: &EditedReconstruction,
    posed: &PosedViews,
    scope: PhotographScope,
    cache: &Cache<'_>,
    progress: &Progress<'_>,
) -> PyResult<Vec<TiledPhotograph>> {
    let phase = progress.phase("decode images");
    let wanted = scope.images(edited);
    let base = &edited.base;
    let paths: Vec<PathBuf> = wanted
        .iter()
        .map(|&i| base.workspace_dir.join(&base.image_set.images[i].name))
        .collect();
    let found = read_photographs(cache.get(), &paths, &phase).map_err(get_err)?;
    let one_pixel = ImageU8::new(1, 1, 3, vec![0; 3])
        .expect("the data holds one byte per channel of every pixel");
    let placeholder = TiledPhotograph::from_image(one_pixel, Gamma::SRGB);
    // A clone copies no pixel.
    let mut photographs = vec![placeholder; posed.cameras.len()];
    for (&i, photograph) in wanted.iter().zip(found) {
        let (width, height) = photograph.layout().level_size(0);
        check_image_matches_camera(&posed.cameras[i], i, width, height)?;
        photographs[i] = photograph;
    }
    Ok(photographs)
}
