// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

use tempfile::TempDir;

use crate::camera::sampler::{read_source_rect, test_pool, LevelRect};
use crate::camera::PhotographCacheOptions;
use crate::progress::Event;

use super::*;

const SIZE: (u32, u32) = (16, 12);

/// The demo reconstruction of 8 images with a [`SIZE`] camera, its photographs
/// written in a directory of its own, which is its workspace.
fn scene() -> (TempDir, SfmrReconstruction) {
    let dir = tempfile::tempdir().unwrap();
    let mut recon = SfmrReconstruction::demo(8);
    recon.workspace_dir = dir.path().to_path_buf();
    let camera = &mut recon.image_set.cameras[0];
    (camera.width, camera.height) = SIZE;
    for (i, image) in recon.image_set.images.iter_mut().enumerate() {
        // Without loss, so the pixels say which photograph was read.
        image.name = format!("image_{i:03}.png");
    }
    for i in 0..recon.image_set.images.len() {
        write_photograph(&recon, i, SIZE);
    }
    (dir, recon)
}

fn path_of(recon: &SfmrReconstruction, image: usize) -> PathBuf {
    photograph_paths(recon, &[image]).remove(0)
}

/// Write the photograph of `image`, every byte of its pixels `image + 1`.
fn write_photograph(recon: &SfmrReconstruction, image: usize, (w, h): (u32, u32)) {
    let value = image as u8 + 1;
    image::RgbImage::from_pixel(w, h, image::Rgb([value; 3]))
        .save(path_of(recon, image))
        .unwrap();
}

fn photographs() -> Arc<PhotographCache> {
    Arc::new(PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 20,
        ..PhotographCacheOptions::default()
    }))
}

fn cache_of(recon: &SfmrReconstruction) -> WorkspaceCache {
    let options = WorkspaceCacheOptions::default();
    WorkspaceCache::new(&recon.workspace_dir, photographs(), options)
}

fn decodes(cache: &WorkspaceCache) -> u64 {
    cache.stats().photographs.decodes
}

/// `read_views`' error; [`ReadViews`] has no `Debug` for `unwrap_err`.
fn refusal(result: Result<ReadViews, WorkspaceCacheError>) -> WorkspaceCacheError {
    result.err().expect("the read is refused")
}

/// The images `views` gives a photograph, by the pixels written for each.
fn read_images(read: &ReadViews) -> Vec<usize> {
    let mut images = Vec::new();
    for (i, view) in read.available_views().iter().enumerate() {
        if let Some(view) = view {
            let corner = LevelRect {
                x0: 0,
                y0: 0,
                x1: 1,
                y1: 1,
            };
            let pixel =
                read_source_rect(view.source, test_pool(), 0, corner, &Progress::none()).unwrap();
            assert_eq!(pixel.image().data(), [i as u8 + 1; 3], "image {i}'s own");
            images.push(i);
        }
    }
    images
}

/// The operations search an index from every thread of the pool, so by default
/// each thread has an archive reader.
#[test]
fn an_index_is_opened_with_a_reader_for_each_thread_of_the_pool() {
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let options = pool.install(WorkspaceCacheOptions::default);
        assert_eq!(options.sift_index.archive_readers, threads);
    }
}

#[test]
fn views_hold_the_photographs_asked_for_and_a_placeholder_elsewhere() {
    let (_dir, recon) = scene();
    let cache = cache_of(&recon);
    // In any order, an image twice.
    let read = cache
        .read_views(&recon, &[5, 1, 5], &Progress::none())
        .unwrap();
    assert_eq!(read_images(&read), [1, 5]);
    assert_eq!((read.tally().read, decodes(&cache)), (2, 2));

    let views = read.views();
    assert_eq!(views.len(), recon.image_set.images.len());
    for (i, view) in views.iter().enumerate() {
        let image = &recon.image_set.images[i];
        assert_eq!((view.camera.width, view.camera.height), SIZE);
        let t = view.cam_from_world.translation;
        assert!((t - image.translation_xyz).norm() < 1e-12, "image {i}");
        let size = view.source.layout().level_size(0);
        assert_eq!(size, if [1, 5].contains(&i) { SIZE } else { (1, 1) });
    }
    assert!(std::ptr::eq(views[0].source, views[7].source));

    // What was read stays: nothing is decoded again.
    let again = cache
        .read_views(&recon, &[1, 5], &Progress::none())
        .unwrap();
    assert_eq!((again.tally().reused, decodes(&cache)), (2, 2));
}

#[test]
fn a_missing_photograph_fails_before_anything_is_decoded() {
    let (_dir, recon) = scene();
    std::fs::remove_file(path_of(&recon, 6)).unwrap();
    let cache = cache_of(&recon);
    let missing = WorkspaceCacheError::Photograph {
        image: "image_006.png".to_owned(),
        error: GetError::NotFound(path_of(&recon, 6)),
    };
    let every: Vec<usize> = (0..8).collect();
    let none = Progress::none();
    assert_eq!(refusal(cache.read_views(&recon, &every, &none)), missing);
    assert_eq!(
        cache.check_photographs(&recon, &every, &none),
        Err(missing.clone())
    );
    assert_eq!(decodes(&cache), 0);
    // An image that is not asked for needs no file.
    assert_eq!(cache.check_photographs(&recon, &[0, 7], &none), Ok(()));
    assert!(cache.read_views(&recon, &[0, 7], &none).is_ok());
    // A read that can do without it leaves it out.
    let read = cache.read_available_views(&recon, &every, &none).unwrap();
    assert_eq!(read_images(&read), [0, 1, 2, 3, 4, 5, 7]);
    assert_eq!((read.tally().unreadable, read.wrong_size_count()), (1, 0));
}

#[test]
fn a_file_that_does_not_decode_is_remembered_until_it_changes() {
    let (_dir, recon) = scene();
    std::fs::write(path_of(&recon, 2), b"not a photograph").unwrap();
    let cache = cache_of(&recon);
    let none = Progress::none();
    let check = || cache.check_photographs(&recon, &[1, 2], &none);
    assert_eq!(check(), Ok(()), "only a decode finds it");

    let error = refusal(cache.read_views(&recon, &[1, 2], &none));
    let WorkspaceCacheError::Photograph {
        image,
        error: GetError::Unreadable(_),
    } = &error
    else {
        panic!("{error}");
    };
    assert_eq!(image, "image_002.png");
    assert_eq!(check(), Err(error), "remembered");

    write_photograph(&recon, 2, SIZE);
    assert_eq!(check(), Ok(()));
    let read = cache.read_views(&recon, &[1, 2], &none).unwrap();
    assert_eq!(read_images(&read), [1, 2]);
}

#[test]
fn a_photograph_of_another_size_than_its_camera_is_refused_or_left_out() {
    let (_dir, recon) = scene();
    write_photograph(&recon, 3, (12, 16));
    let cache = cache_of(&recon);
    assert_eq!(
        refusal(cache.read_views(&recon, &[2, 3], &Progress::none())),
        WorkspaceCacheError::PhotographSize {
            index: 3,
            image: "image_003.png".to_owned(),
            photograph: (12, 16),
            camera: SIZE,
        }
    );
    let read = cache
        .read_available_views(&recon, &[2, 3], &Progress::none())
        .unwrap();
    assert_eq!(read_images(&read), [2]);
    assert_eq!((read.tally().unreadable, read.wrong_size_count()), (0, 1));
}

/// A photograph put in the cache with no file behind it can be read, so the
/// check does not ask for its file.
#[test]
fn a_photograph_put_in_the_cache_needs_no_file() {
    let (_dir, recon) = scene();
    let cache = cache_of(&recon);
    let path = path_of(&recon, 4);
    std::fs::remove_file(&path).unwrap();
    let pixels = vec![5; (SIZE.0 * SIZE.1 * 3) as usize];
    let image = ImageU8::new(SIZE.0, SIZE.1, 3, pixels).unwrap();
    cache.photographs().insert(&path, image);
    let read = cache.read_views(&recon, &[4], &Progress::none()).unwrap();
    assert_eq!((read_images(&read), decodes(&cache)), (vec![4], 0));
}

/// What each of the three requests answers for `images` of `recon`.
fn answers(
    cache: &WorkspaceCache,
    recon: &SfmrReconstruction,
    images: &[usize],
    progress: &Progress<'_>,
) -> [Result<(), WorkspaceCacheError>; 3] {
    [
        cache.read_views(recon, images, progress).map(|_| ()),
        cache
            .read_available_views(recon, images, progress)
            .map(|_| ()),
        cache.check_photographs(recon, images, progress),
    ]
}

#[test]
fn a_reconstruction_is_served_by_any_spelling_of_its_workspace_and_no_other() {
    let (dir, mut recon) = scene();
    let cache = cache_of(&recon);
    std::fs::create_dir(dir.path().join("sub")).unwrap();
    recon.workspace_dir = dir.path().join("sub").join("..");
    assert_ne!(recon.workspace_dir, cache.workspace_dir());
    let none = Progress::none();
    assert_eq!(
        answers(&cache, &recon, &[0], &none),
        [Ok(()), Ok(()), Ok(())]
    );

    let before = cache.stats();
    for other in [
        dir.path().join("sub"),
        dir.path().join("gone"),
        PathBuf::new(),
    ] {
        recon.workspace_dir = other.clone();
        let refused = Err(WorkspaceCacheError::OtherWorkspace {
            reconstruction: other,
            cache: dir.path().to_path_buf(),
        });
        assert_eq!(
            answers(&cache, &recon, &[0], &none),
            [refused.clone(), refused.clone(), refused]
        );
    }
    assert_eq!(cache.stats(), before, "nothing was looked at");
}

/// Directories that are not there are compared as written, the empty one of a
/// reconstruction made in memory included.
#[test]
fn directories_that_do_not_exist_match_as_written() {
    let (dir, _) = scene();
    let gone = dir.path().join("gone");
    assert!(same_directory(&gone, &gone));
    assert!(!same_directory(&gone, &dir.path().join("sub/../gone")));
    assert!(same_directory(Path::new(""), Path::new("")));
    assert!(!same_directory(Path::new(""), Path::new(".")));
}

#[test]
fn an_image_or_a_camera_the_reconstruction_does_not_have_is_an_error() {
    let (_dir, mut recon) = scene();
    let cache = cache_of(&recon);
    let none = Progress::none();
    let error = Err(WorkspaceCacheError::NoSuchImage {
        index: 8,
        image_count: 8,
    });
    assert_eq!(
        answers(&cache, &recon, &[0, 8, 9], &none),
        [error.clone(), error.clone(), error]
    );
    recon.image_set.images[1].camera_index = 7;
    let [read, available, _] = answers(&cache, &recon, &[0], &none);
    for result in [read, available] {
        let Err(WorkspaceCacheError::Cameras(why)) = result else {
            panic!("{result:?}");
        };
        assert!(why.contains("image_001.png"), "{why}");
    }
    assert_eq!(decodes(&cache), 0);
}

#[test]
fn a_cancelled_request_decodes_nothing() {
    let (_dir, recon) = scene();
    let cache = cache_of(&recon);
    let flag = AtomicBool::new(true);
    let progress = Progress::none().cancelled_by(&flag);
    let cancelled = Err(WorkspaceCacheError::Cancelled);
    assert_eq!(
        answers(&cache, &recon, &[0, 1], &progress),
        [cancelled.clone(), cancelled.clone(), cancelled]
    );
    assert_eq!(decodes(&cache), 0);
}

/// A read counts each image once, over the decode and not over the look for
/// the files before it, and opens no phase; the check counts them too.
#[test]
fn a_request_counts_its_images_and_opens_no_phase() {
    let (_dir, recon) = scene();
    let cache = cache_of(&recon);
    let counted = Mutex::new(0);
    let sink = |event: Event<'_>| match event {
        Event::Count { .. } => *counted.lock().unwrap() += 1,
        Event::Enter { phase, .. } => panic!("opened the phase {phase}"),
        _ => {}
    };
    let progress = Progress::to(&sink);
    let counts = || std::mem::take(&mut *counted.lock().unwrap());
    cache
        .check_photographs(&recon, &[0, 1, 2], &progress)
        .unwrap();
    assert_eq!(counts(), 3);
    cache.read_views(&recon, &[0, 1, 2], &progress).unwrap();
    assert_eq!(counts(), 3);
}

/// Two workspaces' caches over one photograph cache share its budget, and
/// `stats` counts both; a clone is the same cache.
#[test]
fn workspaces_share_one_photograph_cache() {
    let ((_a, first), (_b, second)) = (scene(), scene());
    let photographs = photographs();
    let cache = |recon: &SfmrReconstruction| {
        let options = WorkspaceCacheOptions::default();
        WorkspaceCache::new(&recon.workspace_dir, Arc::clone(&photographs), options)
    };
    let (a, b) = (cache(&first), cache(&second));
    a.read_views(&first, &[0], &Progress::none()).unwrap();
    b.read_views(&second, &[0, 1], &Progress::none()).unwrap();
    assert_eq!((decodes(&a), decodes(&b), decodes(&a.clone())), (3, 3, 3));
}

/// A photograph of `size` in memory for each image of `recon`, every byte of its
/// pixels as [`write_photograph`] writes them.
fn in_memory(recon: &SfmrReconstruction, size: (u32, u32)) -> Vec<TiledPhotograph> {
    (0..recon.image_set.images.len())
        .map(|i| {
            let pixels = vec![i as u8 + 1; (size.0 * size.1 * 3) as usize];
            let image = ImageU8::new(size.0, size.1, 3, pixels).unwrap();
            TiledPhotograph::from_image(image, Gamma::SRGB)
        })
        .collect()
}

/// Supplied photographs answer every request with no file read: the workspace
/// here has none. The answers are those of files with the same pixels.
#[test]
fn supplied_photographs_answer_in_place_of_the_files() {
    let (_dir, mut recon) = scene();
    let from_files = cache_of(&recon);
    let elsewhere = tempfile::tempdir().unwrap();
    let read = from_files
        .read_views(&recon, &[5, 1], &Progress::none())
        .unwrap();
    let (images, sizes): (Vec<_>, Vec<_>) = sizes_of(&read);

    recon.workspace_dir = elsewhere.path().to_path_buf();
    let cache = WorkspaceCache::with_photographs(elsewhere.path(), in_memory(&recon, SIZE));
    let none = Progress::none();
    let read = cache.read_views(&recon, &[5, 1, 5], &none).unwrap();
    assert_eq!(sizes_of(&read), (images, sizes));
    assert_eq!(read_images(&read), [1, 5]);
    assert_eq!(read.tally().reused, 2);
    let read = cache.read_available_views(&recon, &[0, 7], &none).unwrap();
    assert_eq!(read_images(&read), [0, 7]);
    assert_eq!(cache.check_photographs(&recon, &[0, 7], &none), Ok(()));
    let stats = cache.stats().photographs;
    assert_eq!((stats.hits, stats.misses, stats.decodes), (0, 0, 0));
}

/// The images `read` has a photograph of, and the size of every view's.
fn sizes_of(read: &ReadViews) -> (Vec<usize>, Vec<(u32, u32)>) {
    let views = read.views();
    let sizes = views.iter().map(|view| view.source.layout().level_size(0));
    (read_images(read), sizes.collect())
}

/// Photographs that are not one per image match no image, whichever image is
/// asked for; and an image the reconstruction does not have, another workspace,
/// a photograph of the wrong size and a cancel are answered as for files.
#[test]
fn supplied_photographs_that_do_not_fit_are_refused() {
    let (dir, mut recon) = scene();
    let none = Progress::none();
    let mut seven = in_memory(&recon, SIZE);
    seven.pop();
    let short = WorkspaceCache::with_photographs(dir.path(), seven);
    let refused = Err(WorkspaceCacheError::SuppliedPhotographs {
        photographs: 7,
        images: 8,
    });
    for images in [&[0][..], &[7]] {
        assert_eq!(
            answers(&short, &recon, images, &none),
            [refused.clone(), refused.clone(), refused.clone()]
        );
    }

    let cache = WorkspaceCache::with_photographs(dir.path(), in_memory(&recon, SIZE));
    let past = Err(WorkspaceCacheError::NoSuchImage {
        index: 8,
        image_count: 8,
    });
    assert_eq!(
        answers(&cache, &recon, &[8], &none),
        [past.clone(), past.clone(), past]
    );
    let flag = AtomicBool::new(true);
    let cancelled = Err(WorkspaceCacheError::Cancelled);
    assert_eq!(
        answers(&cache, &recon, &[0], &none.cancelled_by(&flag)),
        [cancelled.clone(), cancelled.clone(), cancelled]
    );

    let turned = WorkspaceCache::with_photographs(dir.path(), in_memory(&recon, (12, 16)));
    let error = refusal(turned.read_views(&recon, &[3], &none));
    assert!(matches!(
        error,
        WorkspaceCacheError::PhotographSize { index: 3, .. }
    ));
    let read = turned.read_available_views(&recon, &[3], &none).unwrap();
    assert_eq!((read_images(&read), read.wrong_size_count()), (vec![], 1));

    recon.workspace_dir = dir.path().join("other");
    let error = refusal(cache.read_views(&recon, &[0], &none));
    assert!(matches!(error, WorkspaceCacheError::OtherWorkspace { .. }));
}
