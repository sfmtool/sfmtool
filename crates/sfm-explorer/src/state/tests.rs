// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What one frame or one MCP call records about the Image Detail panel's
//! controls: [`super::record_image_detail_changes`] and the texts it writes.

use super::*;

/// The two settings structs at their defaults, as a frame or a tool call
/// starts from.
fn defaults() -> ImageDetailDisplay {
    ImageDetailDisplay {
        feature: FeatureDisplaySettings::default(),
        intrinsics: IntrinsicsDisplaySettings::default(),
    }
}

/// The entries one change records, as text.
///
/// One field per call, so that each text is read back on its own. Nothing
/// here folds — every field is its own run — so a multi-field call reads
/// back as many rows as it changed fields, which
/// `one_entry_per_changed_field` covers.
fn texts(change: impl FnOnce(&mut ImageDetailDisplay)) -> Vec<String> {
    let before = defaults();
    let mut after = before.clone();
    change(&mut after);
    let mut log = ActionLog::new();
    record_image_detail_changes(&mut log, &before, &after);
    log.entries().map(|entry| entry.text.clone()).collect()
}

/// Every row of the catalogue in `specs/gui/action-log.md`, in the words
/// the Image Detail panel's own controls use.
#[test]
fn every_control_records_the_text_the_catalogue_gives_it() {
    assert_eq!(
        texts(|d| d.feature.overlay_mode = OverlayMode::ReprojError),
        ["Overlay Reproj Error"]
    );
    assert_eq!(
        texts(|d| d.feature.overlay_mode = OverlayMode::None),
        ["Overlay None"]
    );
    assert_eq!(
        texts(|d| d.feature.max_features = Some(500)),
        ["Max features 500"]
    );
    assert_eq!(
        texts(|d| {
            d.feature.min_feature_size = Some(2.0);
            d.feature.max_feature_size = Some(40.0);
        }),
        ["Feature size 2.0–40.0 px"]
    );
    assert_eq!(
        texts(|d| d.feature.tracked_only = false),
        ["Tracked only off"]
    );
    assert_eq!(texts(|d| d.intrinsics.enabled = false), ["Intrinsics off"]);
    assert_eq!(
        texts(|d| d.intrinsics.axes = false),
        ["Intrinsics axes off"]
    );
    assert_eq!(
        texts(|d| d.intrinsics.rings = true),
        ["Intrinsics rings on"]
    );
    assert_eq!(
        texts(|d| d.intrinsics.distortion = false),
        ["Intrinsics distortion off"]
    );
    assert_eq!(
        texts(|d| d.intrinsics.distortion_scale = Some(10.0)),
        ["Distortion scale ×10"]
    );
    assert_eq!(texts(|d| d.intrinsics.grid_cols = 32), ["Grid density 32"]);
}

/// The two texts that only a *return* to a default produces.
#[test]
fn lifting_a_filter_records_the_word_for_no_filter() {
    let mut before = defaults();
    before.feature.max_features = Some(500);
    before.feature.min_feature_size = Some(2.0);
    before.feature.max_feature_size = Some(40.0);
    before.intrinsics.distortion_scale = Some(10.0);
    let after = defaults();

    let mut log = ActionLog::new();
    record_image_detail_changes(&mut log, &before, &after);
    // Three fields, three runs, three rows: nothing here folds.
    assert_eq!(log.revision(), 3);
    assert_eq!(log.entries().count(), 3);
    // Each of the three on its own, so every text is read back.
    for (change, text) in [
        (
            Box::new(|d: &mut ImageDetailDisplay| d.feature.max_features = None)
                as Box<dyn FnOnce(&mut ImageDetailDisplay)>,
            "Max features all",
        ),
        (
            Box::new(|d: &mut ImageDetailDisplay| {
                d.feature.min_feature_size = None;
                d.feature.max_feature_size = None;
            }),
            "Feature size filter off",
        ),
        (
            Box::new(|d: &mut ImageDetailDisplay| d.intrinsics.distortion_scale = None),
            "Distortion scale auto",
        ),
    ] {
        let mut after = before.clone();
        change(&mut after);
        let mut log = ActionLog::new();
        record_image_detail_changes(&mut log, &before, &after);
        assert_eq!(
            log.entries().map(|e| e.text.as_str()).collect::<Vec<_>>(),
            [text]
        );
    }
}

/// A diff is not a widget signal: nothing changed, nothing recorded — the
/// hazard `ActionLog::changed` documents cannot arise here.
#[test]
fn an_unchanged_frame_records_nothing() {
    let mut log = ActionLog::new();
    record_image_detail_changes(&mut log, &defaults(), &defaults());
    assert_eq!(log.entries().count(), 0);
    // A drag value moved with the filter off is not a change either: the
    // filter is the pair of options, and the toolbar's persisted values
    // are what it re-derives them from.
    let mut after = defaults();
    after.feature.min_feature_size_value = 3.0;
    record_image_detail_changes(&mut log, &defaults(), &after);
    assert_eq!(log.entries().count(), 0);
}

/// One entry per field, however many a single call changed — and each
/// field is its own run, so all three rows survive and only a repeat of
/// the *same* field folds into the row it already has.
#[test]
fn one_entry_per_changed_field() {
    let before = defaults();
    let mut after = before.clone();
    after.feature.overlay_mode = OverlayMode::TrackLength;
    after.feature.tracked_only = false;
    after.intrinsics.rings = true;
    let mut log = ActionLog::new();
    record_image_detail_changes(&mut log, &before, &after);
    assert_eq!(log.revision(), 3);
    assert_eq!(
        log.entries().map(|e| e.text.as_str()).collect::<Vec<_>>(),
        [
            "Overlay Track Length",
            "Tracked only off",
            "Intrinsics rings on"
        ]
    );
    let mut later = after.clone();
    later.intrinsics.rings = false;
    record_image_detail_changes(&mut log, &after, &later);
    assert_eq!(
        log.entries().map(|e| e.text.as_str()).collect::<Vec<_>>(),
        [
            "Overlay Track Length",
            "Tracked only off",
            "Intrinsics rings off"
        ],
        "the repeat did not fold into its own field's row"
    );
}

/// The wire spellings the MCP surface takes, round-tripping through the
/// enum they name — and exact, so a GUI label is not a mode name.
#[test]
fn every_overlay_mode_round_trips_through_its_wire_name() {
    for mode in OverlayMode::ALL {
        assert_eq!(OverlayMode::from_wire_name(mode.wire_name()), Some(mode));
        assert!(OverlayMode::all_wire_names().contains(mode.wire_name()));
    }
    assert_eq!(OverlayMode::from_wire_name("Features"), None);
    assert_eq!(OverlayMode::from_wire_name("reproj error"), None);
}

// ── The `.sift` read the overlays ask for ───────────────────────────────

/// Neither a warm cache nor a missing companion is a stage.
///
/// The panels ask on every frame, so a row for either would land in every
/// entry those frames settle, saying only that the question was asked. What is
/// left is the read itself, which is the row the design's table names.
#[test]
fn only_a_real_sift_read_records_a_stage() {
    let recon = SfmrReconstruction::demo(8);
    let image = ImageRef::new(ReconId::next(), 0);

    // Warm: the cache already holds more features than the caller asked for.
    let mut cache = HashMap::new();
    cache.insert(
        image,
        CachedSiftFeatures {
            positions_xy: vec![[1.0, 2.0]; 4],
            affine_shapes: vec![[[1.0, 0.0], [0.0, 1.0]]; 4],
            read_count: 4,
            other_extraction: None,
        },
    );
    let collector = crate::progress::Collector::new(false);
    assert!(
        ensure_sift_cached(&mut cache, &recon, image, 2, &collector.progress()).is_some(),
        "a warm cache answered nothing"
    );
    assert!(
        collector.take().is_empty(),
        "a cache hit left a row in every frame's entry"
    );

    // Missing: a demo value has no `.sift` companions on disk at all.
    let mut cache = HashMap::new();
    let collector = crate::progress::Collector::new(false);
    assert!(
        ensure_sift_cached(&mut cache, &recon, image, 2, &collector.progress()).is_none(),
        "there is no file to read"
    );
    assert!(
        collector.take().is_empty(),
        "a failed read left a row in every frame's entry"
    );
}

/// A `.sift` file of another extraction answers nothing, as a missing one does,
/// and is not opened again while it stays as it is. The right file put back is
/// read.
#[test]
fn a_sift_file_of_another_extraction_gives_no_features() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id) = edits::tests::convertible_state(dir.path());
    let recon = state.scene[0].recon();
    let image = ImageRef::new(id, 0);
    let path = recon.sift_path_for_image(0).unwrap();
    let right = std::fs::read(&path).unwrap();
    let ask = |cache: &mut HashMap<ImageRef, CachedSiftFeatures>| {
        let collector = crate::progress::Collector::new(false);
        let found = ensure_sift_cached(cache, recon, image, 2, &collector.progress())
            .map(|features| features.positions_xy.clone());
        let stages = collector.take();
        assert_eq!(stages.is_empty(), found.is_none(), "a refusal is no stage");
        found
    };

    let mut cache = HashMap::new();
    let expected = ask(&mut cache).expect("the file the value was built from");

    // Another image's file, whose features are at other pixels.
    std::fs::copy(recon.sift_path_for_image(1).unwrap(), &path).unwrap();
    cache.clear();
    assert_eq!(ask(&mut cache), None);

    // The right file, under the stamp the refusal remembers: not opened.
    std::fs::write(&path, &right).unwrap();
    let modified = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1 << 30);
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(modified)
        .unwrap();
    let entry = cache.get_mut(&image).expect("the refusal is remembered");
    entry.other_extraction = Some((right.len() as u64, Some(modified)));
    assert_eq!(ask(&mut cache), None);

    // Under another stamp it is opened, checked and read.
    cache.get_mut(&image).unwrap().other_extraction = Some((0, None));
    assert_eq!(ask(&mut cache), Some(expected));
}

/// A step that asks for an image's feature says whether its file is another
/// extraction or cannot be read, also once a refused file is gone.
#[test]
fn a_step_without_features_says_whether_the_file_is_another_extraction() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = edits::tests::convertible_state(dir.path());
    let image = ImageRef::new(id, 0);
    let name = state.image_name(image);
    let path = state.scene[0].recon().sift_path_for_image(0).unwrap();
    let ask = |state: &mut AppState| state.sift_feature(image, 0).err();
    assert_eq!(ask(&mut state), None);

    std::fs::copy(
        state.scene[0].recon().sift_path_for_image(1).unwrap(),
        &path,
    )
    .unwrap();
    state.sift_cache.clear();
    let other =
        format!("The .sift file of {name} is not the one the reconstruction was built from.");
    assert_eq!(ask(&mut state), Some(other));

    std::fs::remove_file(&path).unwrap();
    let missing = format!("No .sift file could be read for {name}.");
    assert_eq!(ask(&mut state), Some(missing));
}

/// A cached prefix of a `.sift` file says nothing of the features past it:
/// when the file is gone before a longer read, the reason is that no file
/// could be read, while a feature the prefix holds keeps its pixel.
#[test]
fn a_feature_past_the_cached_prefix_of_a_deleted_sift_file_could_not_be_read() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = edits::tests::convertible_state(dir.path());
    let image = ImageRef::new(id, 0);
    let name = state.image_name(image);
    state.sift_feature(image, 0).expect("the file is there");
    std::fs::remove_file(state.scene[0].recon().sift_path_for_image(0).unwrap()).unwrap();

    // Points 0 and 8 are features 0 and 8 of images 0 and 1.
    let mut ask = |index: u32| {
        let point = PointRef::new(id, index as usize);
        let edited = state.scene[0].edited();
        cache_track_sift(&mut state.sift_cache, edited, point, &Progress::none());
        let view = edited.point(index).expect("a live point");
        assert_eq!(view.observations()[0].image_index, 0);
        observation_xy(&state.sift_cache, edited, point, &view, 0)
    };
    assert_eq!(ask(0), Ok([100.0, 200.0]));
    assert_eq!(
        ask(8),
        Err(format!("No .sift file could be read for {name}."))
    );
}
