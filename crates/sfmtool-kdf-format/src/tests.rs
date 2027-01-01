// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use sfmtool_progress::Progress;

use crate::*;

/// What `err`, an error about the `.kdf` file at `path`, says is wrong with
/// it, checking that it names the file.
pub(crate) fn problem_in(err: KdfError, path: &Path) -> KdfError {
    match err {
        KdfError::InFile {
            path: named,
            source,
        } if named == path => *source,
        other => panic!("{other:?} does not name {}", path.display()),
    }
}

fn tiny_u8<'a>(vectors: &'a [u8]) -> KdfForestData<'a, u8> {
    KdfForestData {
        vectors,
        feature_count: 3,
        dimension: 2,
        trees: vec![KdfTree {
            nodes: vec![
                KdfNode::Internal {
                    split_dimension: 0,
                    split: 1,
                    left: 1,
                    right: 2,
                },
                KdfNode::Leaf { start: 0, len: 2 },
                KdfNode::Leaf { start: 2, len: 1 },
            ],
            feature_ids: vec![0, 1, 2],
        }],
        provenance: None,
        descriptor_order: None,
    }
}

fn roomy() -> KdfOpenOptions {
    KdfOpenOptions {
        cache_bytes: 4096,
        max_in_flight_bytes: 4096,
        max_chunk_bytes: 4096,
        max_metadata_bytes: 1 << 20,
        ..Default::default()
    }
}

/// An `archive_readers` outside `1..=MAX_ARCHIVE_READERS` is refused by name
/// before the file is opened. The file does not exist, so a count that passes the
/// check, by right or because the check is missing, ends as an I/O error with
/// no handle opened.
#[test]
fn an_archive_reader_count_out_of_range_is_refused_before_the_file_is_opened() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.kdf");
    let open = |archive_readers| {
        let options = KdfOpenOptions {
            archive_readers,
            ..roomy()
        };
        KdfFile::<u8>::open(&missing, options).err().unwrap()
    };
    let max = KdfOpenOptions::MAX_ARCHIVE_READERS;
    for (readers, why) in [
        (0, "at least 1, got 0".to_string()),
        (max + 1, "at most 4096, got 4097".to_string()),
        (usize::MAX, format!("at most 4096, got {}", usize::MAX)),
    ] {
        match open(readers) {
            KdfError::InvalidOptions(got) => {
                assert_eq!(got, format!("archive_readers must be {why}"))
            }
            other => panic!("{readers}: {other:?}"),
        }
    }
    for readers in [1, max] {
        let error = open(readers);
        assert!(
            matches!(&error, KdfError::IoPath { source, .. }
                if source.kind() == std::io::ErrorKind::NotFound),
            "{readers}: {error:?}"
        );
    }
}

#[test]
fn default_descriptor_block_target_is_two_kib() {
    assert_eq!(
        KdfWriteOptions::default().target_descriptor_block_bytes,
        2 << 10
    );
}

#[test]
fn round_trip_descriptor_corpus() {
    let vectors = [0, 0, 1, 1, 9, 9];
    let options = KdfWriteOptions {
        target_chunk_bytes: 90,
        target_descriptor_block_bytes: 2,
        ..Default::default()
    };
    {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.kdf");
        write_kdf(&path, &tiny_u8(&vectors), None, &options, &Progress::none()).unwrap();
        let file = KdfFile::<u8>::open(&path, roomy()).unwrap();
        assert_eq!(file.len(), 3);
        let root = file.root(0).unwrap();
        let DecodedNode::Internal { left, right, .. } = file.node(0, root).unwrap() else {
            panic!()
        };
        assert_eq!(left.logical, 1);
        assert_eq!(right.logical, 2);
        let leaf = file.leaf(0, left).unwrap();
        assert_eq!(leaf.feature_ids, [0, 1]);
        assert_eq!(file.vector(2).unwrap(), [9, 9]);
        let verified = verify_kdf_counts::<u8>(&path, roomy(), &Progress::none()).unwrap();
        assert_eq!(verified.features, 3);
        assert_eq!(read_kdf_workspace(&path).unwrap(), None);
    }
}

#[test]
fn source_origins_are_lazy_and_keep_requested_order() {
    let vectors = [0, 0, 1, 1, 9, 9];
    let sources = KdfSiftSources {
        workspace: KdfWorkspaceMetadata {
            absolute_path: "x".into(),
            relative_path: ".".into(),
            contents: KdfWorkspaceContents {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({}),
                feature_prefix_dir: "features/sift".into(),
            },
        },
        image_names: vec!["a.jpg".into(), "b.jpg".into()],
        feature_tool_hashes: vec![[1; 16], [2; 16]],
        sift_content_hashes: vec![[3; 16], [4; 16]],
        origins: vec![
            FeatureOrigin {
                image_index: 0,
                image_feature_index: 4,
            },
            FeatureOrigin {
                image_index: 1,
                image_feature_index: 7,
            },
            FeatureOrigin {
                image_index: 0,
                image_feature_index: 8,
            },
        ],
        geometry: vec![
            [[10.0, 11.0], [1.0, 0.0], [0.0, 1.0]],
            [[20.0, 21.0], [2.0, 0.0], [0.0, 2.0]],
            [[30.0, 31.0], [3.0, 0.0], [0.0, 3.0]],
        ],
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("origins.kdf");
    let options = KdfWriteOptions {
        origin_block_rows: 2,
        target_descriptor_block_bytes: 256,
        ..Default::default()
    };
    // Source mode deliberately requires real SIFT-shaped descriptors.
    let mut sift_vectors = vec![0u8; 3 * 128];
    sift_vectors[128] = 1;
    sift_vectors[256] = 9;
    let mut data = tiny_u8(&vectors);
    data.vectors = &sift_vectors;
    data.dimension = 128;
    let descriptor_order = [2, 0, 1];
    data.descriptor_order = Some(&descriptor_order);
    write_kdf(&path, &data, Some(&sources), &options, &Progress::none()).unwrap();
    assert_eq!(
        read_kdf_workspace(&path).unwrap().as_ref(),
        Some(&sources.workspace)
    );
    let file = KdfFile::<u8>::open(&path, roomy()).unwrap();
    assert_eq!(file.io_stats().read_calls, 0);
    assert_eq!(file.descriptor_block_shape(), (2, 2));
    assert_eq!(
        file.descriptor_block_vectors(0).unwrap(),
        [&sift_vectors[256..384], &sift_vectors[0..128]].concat()
    );
    assert_eq!(
        file.feature_geometry_block(0).unwrap().unwrap().as_slice(),
        [sources.geometry[2], sources.geometry[0]]
    );
    let got = file.resolve_origins(&[2, 0, 2]).unwrap().unwrap();
    assert_eq!(
        got,
        [sources.origins[2], sources.origins[0], sources.origins[2]]
    );
    assert_eq!(file.image_table().unwrap().names, sources.image_names);
    assert_eq!(
        file.resolve_feature_geometry(&[2, 0, 2]).unwrap().unwrap(),
        [
            sources.geometry[2],
            sources.geometry[0],
            sources.geometry[2]
        ]
    );
}

#[test]
fn rejects_existing_destination_and_invalid_row_map_budget() {
    let vectors = [0, 0, 1, 1, 9, 9];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.kdf");
    let options = KdfWriteOptions {
        target_descriptor_block_bytes: 2,
        ..Default::default()
    };
    write_kdf(&path, &tiny_u8(&vectors), None, &options, &Progress::none()).unwrap();
    let refused = write_kdf(&path, &tiny_u8(&vectors), None, &options, &Progress::none());
    assert!(
        matches!(&refused, Err(KdfError::Io(e)) if e.kind() == std::io::ErrorKind::AlreadyExists),
        "{refused:?}"
    );
    let options = KdfOpenOptions {
        max_address_map_bytes: 4,
        ..roomy()
    };
    assert!(matches!(
        KdfFile::<u8>::open(Path::new(&path), options).map_err(|e| problem_in(e, Path::new(&path))),
        Err(KdfError::ResourceLimit(_))
    ));
}

#[test]
fn corruption_in_lazy_descriptor_is_deferred_until_access() {
    use std::io::{Read, Write};
    use zip::write::SimpleFileOptions;

    let vectors = [0, 0, 1, 1, 9, 9];
    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("good.kdf");
    let corrupt = dir.path().join("corrupt.kdf");
    write_kdf(
        &good,
        &tiny_u8(&vectors),
        None,
        &KdfWriteOptions {
            target_descriptor_block_bytes: 2,
            ..Default::default()
        },
        &Progress::none(),
    )
    .unwrap();
    let mut input = zip::ZipArchive::new(std::fs::File::open(&good).unwrap()).unwrap();
    let mut output = zip::ZipWriter::new(std::fs::File::create(&corrupt).unwrap());
    for i in 0..input.len() {
        let mut entry = input.by_index(i).unwrap();
        let name = entry.name().unwrap().into_owned();
        let mut raw = Vec::new();
        entry.read_to_end(&mut raw).unwrap();
        // The descriptor corpus is one entry of per-block frames, so damaging
        // block 0 means damaging the first frame in it. Byte 8 is inside that
        // frame and past its magic, so reading the block fails to decode it —
        // and does so when the block is asked for, not at open. What a read
        // cannot tell is whether a frame that decodes holds the right bytes; only
        // the full verification compares those with the section digest, as
        // `a_section_that_does_not_match_its_digest_is_a_verdict_naming_it`
        // tests. The verification below fails to decode this frame, as the read
        // does.
        if name.starts_with("features/corpus.") {
            assert!(raw.len() > 8, "corpus container is unexpectedly small");
            raw[8] ^= 0x55;
        }
        output
            .start_file(
                name,
                SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored),
            )
            .unwrap();
        output.write_all(&raw).unwrap();
    }
    output.finish().unwrap();
    let file = KdfFile::<u8>::open(&corrupt, roomy()).unwrap();
    assert_eq!(file.io_stats().read_calls, 0);
    assert!(file.vector(0).is_err());
    assert!(verify_kdf_counts::<u8>(&corrupt, roomy(), &Progress::none()).is_err());
}

/// The per-section decoded sizes must be the real uncompressed lengths, not the
/// stored frame lengths the ZIP directory reports.
///
/// Entries are STORE-wrapped zstd frames, so `uncompressed_size` from the
/// directory equals the compressed size for every entry — a summary built on it
/// reports a 100% compression ratio everywhere, which looks like a plausible
/// answer rather than a broken one. This asserts against sizes computed from the
/// data that was written.
#[test]
fn summary_decoded_sizes_are_uncompressed_lengths() {
    // Highly compressible: all-zero vectors, so a correct decoded size must
    // come out far larger than the stored frame.
    let vectors = vec![0u8; 3 * 2];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sizes.kdf");
    write_kdf(
        &path,
        &tiny_u8(&vectors),
        None,
        &KdfWriteOptions {
            target_descriptor_block_bytes: 2,
            ..Default::default()
        },
        &Progress::none(),
    )
    .unwrap();

    let summary = kdf_summary(&path, 1 << 20).unwrap();
    let section = |name: &str| {
        summary
            .sections
            .iter()
            .find(|s| s.section == name)
            .unwrap_or_else(|| panic!("no {name} section"))
    };

    // The chunk's three integer arrays share one entry: ten uint32 node columns
    // per node, one uint8 split per node, one uint32 feature ID per feature.
    // Three nodes and three features here.
    let chunks = section("tree_chunks");
    assert_eq!(chunks.entries, 1, "the integer arrays share one entry");
    assert_eq!(
        chunks.decoded_bytes,
        3 * 10 * 4 + 3 + 3 * 4,
        "decoded size must come from the shape in the name"
    );
    // Vectors stay in their own framed corpus, so their bytes are attributable.
    let vectors = section("descriptors");
    assert_eq!(vectors.entries, 1);
    assert_eq!(vectors.decoded_bytes, 3 * 2);
    // The regression this guards: reading the size off the ZIP directory would
    // report the stored frame instead, making the two equal.
    assert_ne!(
        chunks.decoded_bytes, chunks.compressed_bytes,
        "decoded size looks like the stored frame length"
    );

    // The JSON entries are decoded rather than guessed, so they are nonzero and
    // differ from their stored frames.
    let metadata = section("metadata");
    assert!(metadata.decoded_bytes > 0);
    assert!(
        metadata.decoded_bytes > metadata.compressed_bytes,
        "JSON should compress: {metadata:?}"
    );

    // Nothing may be left unaccounted for.
    let summed: u64 = summary.sections.iter().map(|s| s.decoded_bytes).sum();
    assert_eq!(summed, summary.payload_decoded_bytes);
    assert!(summary.file_bytes > summary.payload_compressed_bytes);
}

/// A file accounts for its descriptor corpus and row map.
#[test]
fn summary_accounts_for_the_corpus_and_row_map() {
    let vectors = [0u8, 0, 1, 1, 9, 9];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corpus.kdf");
    write_kdf(
        &path,
        &tiny_u8(&vectors),
        None,
        &KdfWriteOptions {
            target_descriptor_block_bytes: 2,
            ..Default::default()
        },
        &Progress::none(),
    )
    .unwrap();

    let summary = kdf_summary(&path, 1 << 20).unwrap();
    let names: Vec<&str> = summary
        .sections
        .iter()
        .map(|s| s.section.as_str())
        .collect();
    assert!(names.contains(&"descriptors"));
    assert!(names.contains(&"storage_row_map"));
    assert!(!names.contains(&"tree_vectors"));

    let row_map = summary
        .sections
        .iter()
        .find(|s| s.section == "storage_row_map")
        .unwrap();
    // One uint32 storage row per feature.
    assert_eq!(row_map.decoded_bytes, 3 * 4);
}

/// An explicit storage order is honoured, and answers do not depend on it.
///
/// The row map is what a reader follows, so reordering the corpus must be
/// invisible above the storage layer — that invisibility is what makes an
/// ordering policy safe to change.
#[test]
fn an_explicit_descriptor_order_is_stored_and_changes_no_answer() {
    let vectors = [0u8, 0, 1, 1, 9, 9];
    let dir = tempfile::tempdir().unwrap();
    let options = KdfWriteOptions {
        target_chunk_bytes: 90,
        target_descriptor_block_bytes: 2,
        ..Default::default()
    };

    let mut reference = None;
    for order in [None, Some(&[2u32, 0, 1][..]), Some(&[1u32, 2, 0][..])] {
        let path = dir
            .path()
            .join(format!("{}.kdf", order.map_or(0, |o| o[0] + 1)));
        let mut data = tiny_u8(&vectors);
        data.descriptor_order = order;
        write_kdf(&path, &data, None, &options, &Progress::none()).unwrap();
        let file = KdfFile::<u8>::open(&path, roomy()).unwrap();
        // Feature IDs, not rows: the same ID must give the same vector whatever
        // row it was stored in.
        let got: Vec<Vec<u8>> = (0..3).map(|id| file.vector(id).unwrap()).collect();
        assert_eq!(
            got,
            vec![vec![0, 0], vec![1, 1], vec![9, 9]],
            "order={order:?}"
        );
        verify_kdf_counts::<u8>(&path, roomy(), &Progress::none()).unwrap();
        match &reference {
            None => reference = Some(got),
            Some(first) => assert_eq!(first, &got),
        }
    }
}

/// A storage order that is not a permutation is refused, with the reason named.
#[test]
fn a_malformed_descriptor_order_is_refused() {
    let vectors = [0u8, 0, 1, 1, 9, 9];
    let dir = tempfile::tempdir().unwrap();
    for (order, want) in [
        (&[0u32, 1][..], "expected 3"),
        (&[0u32, 1, 1][..], "repeats"),
        (&[0u32, 1, 7][..], "out-of-range"),
    ] {
        let path = dir.path().join(format!(
            "bad{}.kdf",
            order.len() * 10 + order[2 % order.len()] as usize
        ));
        let mut data = tiny_u8(&vectors);
        data.descriptor_order = Some(order);
        let err = write_kdf(
            &path,
            &data,
            None,
            &KdfWriteOptions {
                target_descriptor_block_bytes: 2,
                ..Default::default()
            },
            &Progress::none(),
        )
        .expect_err("must reject")
        .to_string();
        assert!(err.contains(want), "order={order:?} gave {err:?}");
    }
}

// ── Reporting and cancellation ──────────────────────────────────────────

/// A corpus with SIFT sources, which is the shape a write reports every stage
/// of: it carries the image table, the origins and the geometry blocks a
/// generic corpus has none of.
fn sourced() -> KdfSiftSources {
    KdfSiftSources {
        workspace: KdfWorkspaceMetadata {
            absolute_path: "x".into(),
            relative_path: ".".into(),
            contents: KdfWorkspaceContents {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({}),
                feature_prefix_dir: "features/sift".into(),
            },
        },
        image_names: vec!["a.jpg".into(), "b.jpg".into()],
        feature_tool_hashes: vec![[1; 16], [2; 16]],
        sift_content_hashes: vec![[3; 16], [4; 16]],
        origins: vec![
            FeatureOrigin {
                image_index: 0,
                image_feature_index: 4,
            },
            FeatureOrigin {
                image_index: 1,
                image_feature_index: 7,
            },
            FeatureOrigin {
                image_index: 0,
                image_feature_index: 8,
            },
        ],
        geometry: vec![
            [[10.0, 11.0], [1.0, 0.0], [0.0, 1.0]],
            [[20.0, 21.0], [2.0, 0.0], [0.0, 2.0]],
            [[30.0, 31.0], [3.0, 0.0], [0.0, 3.0]],
        ],
    }
}

/// The 128-D uint8 corpus SIFT sources require, as the writer sees it.
fn sift_shaped(vectors: &[u8]) -> KdfForestData<'_, u8> {
    let mut data = tiny_u8(vectors);
    data.dimension = 128;
    data
}

/// The write says where it has got to, and writes the same bytes it writes
/// when nobody is listening.
#[test]
fn a_reporting_write_climbs_to_the_end_and_writes_the_same_file() {
    use sfmtool_progress::Event;
    use std::sync::Mutex;

    let mut vectors = vec![0u8; 3 * 128];
    vectors[128] = 1;
    vectors[256] = 9;
    let sources = sourced();
    let options = KdfWriteOptions {
        origin_block_rows: 2,
        target_descriptor_block_bytes: 256,
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();

    let quiet = dir.path().join("quiet.kdf");
    write_kdf(
        &quiet,
        &sift_shaped(&vectors),
        Some(&sources),
        &options,
        &Progress::none(),
    )
    .unwrap();

    let seen = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Fraction { of_whole } = event {
            seen.lock().unwrap().push(of_whole);
        }
    };
    let loud = dir.path().join("loud.kdf");
    write_kdf(
        &loud,
        &sift_shaped(&vectors),
        Some(&sources),
        &options,
        &Progress::to(&sink),
    )
    .unwrap();

    let fractions = seen.into_inner().unwrap();
    assert!(!fractions.is_empty(), "a write that said nothing");
    assert!(
        fractions.windows(2).all(|w| w[1] >= w[0]),
        "the fractions ran backwards: {fractions:?}"
    );
    assert!(
        fractions.iter().all(|f| (0.0..=1.0).contains(f)),
        "{fractions:?}"
    );
    assert_eq!(
        fractions.last().copied(),
        Some(1.0),
        "a finished write ends at its end"
    );
    // Reporting is not part of the file: the two archives are the same bytes.
    assert_eq!(
        std::fs::read(&quiet).unwrap(),
        std::fs::read(&loud).unwrap(),
        "the reporting write wrote different bytes"
    );
}

/// A corpus wide enough that every stage of the write has real work to divide:
/// several batches of descriptor and geometry blocks, several origin blocks, and
/// several chunks in each of its trees.
///
/// Feature `i`'s leading coordinate rises with `i`, so splitting a contiguous
/// range at the coordinate of its middle feature is a split every feature
/// honours, and the trees this builds are trees a full verification accepts.
fn many_blocked(features: usize, leaf: usize) -> (Vec<u8>, KdfForestData<'static, u8>) {
    let dim = 128;
    let mut vectors = vec![0u8; features * dim];
    for i in 0..features {
        vectors[i * dim] = (i * 256 / features) as u8;
        vectors[i * dim + 1] = (i % 251) as u8;
    }
    let leading: Vec<u8> = (0..features).map(|i| (i * 256 / features) as u8).collect();
    let mut nodes = Vec::new();
    build_balanced(&leading, 0, features, leaf, &mut nodes);
    let feature_ids: Vec<u32> = (0..features as u32).collect();
    let data = KdfForestData {
        vectors: &[],
        feature_count: features,
        dimension: dim,
        trees: vec![
            KdfTree {
                nodes: nodes.clone(),
                feature_ids: feature_ids.clone(),
            },
            KdfTree { nodes, feature_ids },
        ],
        provenance: None,
        descriptor_order: None,
    };
    (vectors, data)
}

/// Append the subtree over `lo..hi` in preorder, returning its arena index.
fn build_balanced(
    leading: &[u8],
    lo: usize,
    hi: usize,
    leaf: usize,
    nodes: &mut Vec<KdfNode<u8>>,
) -> u32 {
    let here = nodes.len() as u32;
    if hi - lo <= leaf {
        nodes.push(KdfNode::Leaf {
            start: lo as u32,
            len: (hi - lo) as u32,
        });
        return here;
    }
    let mid = lo + (hi - lo) / 2;
    nodes.push(KdfNode::Leaf { start: 0, len: 1 });
    let left = build_balanced(leading, lo, mid, leaf, nodes);
    let right = build_balanced(leading, mid, hi, leaf, nodes);
    nodes[here as usize] = KdfNode::Internal {
        split_dimension: 0,
        split: leading[mid],
        left,
        right,
    };
    here
}

/// The archive is decided by the data, not by how many threads compressed it.
///
/// Blocks and chunks are compressed across the thread pool in ordered batches,
/// so the one thing that could go wrong is an ordering or a carried-over
/// compression state — either of which would show up as different bytes here.
/// A single-threaded pool takes the same path as a sixteen-threaded one, so this
/// compares the work divided against the work not divided at all.
#[test]
fn the_written_bytes_do_not_depend_on_the_thread_count() {
    let features = 4096;
    let (vectors, mut data) = many_blocked(features, 8);
    data.vectors = &vectors;
    let sources = KdfSiftSources {
        image_names: (0..8).map(|i| format!("image{i}.jpg")).collect(),
        feature_tool_hashes: vec![[1; 16]; 8],
        sift_content_hashes: vec![[2; 16]; 8],
        origins: (0..features)
            .map(|i| FeatureOrigin {
                image_index: (i / 512) as u32,
                image_feature_index: (i % 512) as u32,
            })
            .collect(),
        geometry: (0..features)
            .map(|i| [[i as f32, 1.0], [1.0, 0.0], [0.0, 1.0]])
            .collect(),
        ..sourced()
    };
    let options = KdfWriteOptions {
        target_descriptor_block_bytes: 128,
        target_chunk_bytes: 4096,
        origin_block_rows: 512,
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();

    let mut written = Vec::new();
    for threads in [1usize, 2, 16] {
        let path = dir.path().join(format!("threads-{threads}.kdf"));
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| write_kdf(&path, &data, Some(&sources), &options, &Progress::none()))
            .unwrap();
        written.push((threads, std::fs::read(&path).unwrap()));
    }
    for (threads, bytes) in &written[1..] {
        assert_eq!(
            written[0].1.len(),
            bytes.len(),
            "{threads} threads wrote a file of a different size"
        );
        assert!(
            written[0].1 == *bytes,
            "{threads} threads wrote different bytes"
        );
    }

    // And the one file they all wrote is a file that verifies: the digests it
    // records are the digests of the bytes it holds, and its trees describe the
    // corpus they were built over.
    let path = dir.path().join("threads-1.kdf");
    let report =
        verify_kdf_counts::<u8>(&path, KdfOpenOptions::default(), &Progress::none()).unwrap();
    assert_eq!(report.features, features);
    assert_eq!(report.descriptor_blocks, features);
    assert_eq!(report.origin_blocks, 8);
    assert!(report.chunks > 2 * 2, "{report:?} has too few chunks");
}

/// A write that is asked to stop stops, and leaves no file where it was going.
#[test]
fn a_write_that_is_asked_to_stop_leaves_nothing_behind() {
    use std::sync::atomic::AtomicBool;

    let mut vectors = vec![0u8; 3 * 128];
    vectors[128] = 1;
    let sources = sourced();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stopped.kdf");
    let flag = AtomicBool::new(true);
    let stopped = write_kdf(
        &path,
        &sift_shaped(&vectors),
        Some(&sources),
        &KdfWriteOptions::default(),
        &Progress::none().cancelled_by(&flag),
    );
    assert!(
        matches!(stopped, Err(KdfError::Cancelled(_))),
        "{stopped:?}"
    );
    assert!(!path.exists(), "a cancelled write left a file");
    // Nor a temporary one beside it: the whole directory is as it was.
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

/// A write that may replace puts its corpus where the old one was, and leaves
/// one file behind rather than a temporary sibling as well.
#[test]
fn a_replacing_write_puts_its_corpus_where_the_old_one_was() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.kdf");
    let options = KdfWriteOptions {
        target_descriptor_block_bytes: 2,
        replace_existing: true,
        ..Default::default()
    };
    let first = [0u8, 0, 1, 1, 9, 9];
    write_kdf(&path, &tiny_u8(&first), None, &options, &Progress::none()).unwrap();

    let second = [3u8, 3, 4, 4, 5, 5];
    write_kdf(&path, &tiny_u8(&second), None, &options, &Progress::none()).unwrap();

    let file = KdfFile::<u8>::open(&path, roomy()).unwrap();
    assert_eq!(
        file.vector(2).unwrap(),
        [5, 5],
        "the corpus that was there is still there"
    );
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "the replacing write left something beside the file it wrote"
    );
}

/// A replacing write that is asked to stop leaves the file it was going to
/// replace byte for byte as it was, and nothing of its own beside it.
#[test]
fn a_cancelled_replacing_write_leaves_the_file_that_is_there() {
    use std::sync::atomic::AtomicBool;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.kdf");
    let options = KdfWriteOptions {
        target_descriptor_block_bytes: 2,
        replace_existing: true,
        ..Default::default()
    };
    let vectors = [0u8, 0, 1, 1, 9, 9];
    write_kdf(&path, &tiny_u8(&vectors), None, &options, &Progress::none()).unwrap();
    let before = std::fs::read(&path).unwrap();

    let flag = AtomicBool::new(true);
    let stopped = write_kdf(
        &path,
        &tiny_u8(&[3, 3, 4, 4, 5, 5]),
        None,
        &options,
        &Progress::none().cancelled_by(&flag),
    );
    assert!(
        matches!(stopped, Err(KdfError::Cancelled(_))),
        "{stopped:?}"
    );
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "a cancelled replacing write replaced the file anyway"
    );
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "a cancelled replacing write left a temporary file behind"
    );
}

/// A `.kdf` at `path` of one feature per entry of `images`, the row of the
/// image the feature is in, with `rows` features in an origin block.
fn write_features_of(path: &Path, images: &[u32], image_count: usize, rows: usize) {
    let n = images.len();
    let mut next_row = vec![0; image_count];
    let origins = images.iter().map(|&image_index| {
        let row = &mut next_row[image_index as usize];
        *row += 1;
        FeatureOrigin {
            image_index,
            image_feature_index: *row - 1,
        }
    });
    let sources = KdfSiftSources {
        workspace: KdfWorkspaceMetadata {
            absolute_path: "x".into(),
            relative_path: ".".into(),
            contents: KdfWorkspaceContents {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({}),
                feature_prefix_dir: "features/sift".into(),
            },
        },
        image_names: (0..image_count).map(|i| format!("{i}.jpg")).collect(),
        feature_tool_hashes: vec![[1; 16]; image_count],
        sift_content_hashes: vec![[2; 16]; image_count],
        origins: origins.collect(),
        geometry: vec![[[1.0, 2.0], [1.0, 0.0], [0.0, 1.0]]; n],
    };
    let vectors = vec![0; n * 128];
    let data = KdfForestData {
        vectors: &vectors,
        feature_count: n,
        dimension: 128,
        trees: vec![KdfTree {
            nodes: vec![KdfNode::Leaf {
                start: 0,
                len: n as u32,
            }],
            feature_ids: (0..n as u32).collect(),
        }],
        provenance: None,
        descriptor_order: None,
    };
    let options = KdfWriteOptions {
        origin_block_rows: rows,
        ..Default::default()
    };
    write_kdf(path, &data, Some(&sources), &options, &Progress::none()).unwrap();
}

/// How many times the cache's lock was taken for a block since the last reset.
fn pins(file: &KdfFile<u8>) -> u64 {
    let stats = file.io_stats();
    stats.cache_hits + stats.cache_misses
}

/// A run of IDs in one origin block pins it once, however many they are, and a
/// list that comes back to a block pins it again, in request order.
#[test]
fn a_run_of_origins_in_one_block_takes_one_pin() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("runs.kdf");
    write_features_of(&path, &[0; 10], 1, 4);
    let file = KdfFile::<u8>::open(&path, roomy()).unwrap();
    for (ids, expected) in [
        ((0..10).collect::<Vec<u32>>(), 3),
        (vec![3, 0, 3, 1], 1),
        (vec![0, 9, 1], 3),
        (vec![], 0),
    ] {
        file.reset_io_stats();
        let origins = file.resolve_origins(&ids).unwrap().unwrap();
        let rows: Vec<u32> = origins.iter().map(|o| o.image_feature_index).collect();
        assert_eq!(rows, ids);
        assert_eq!(pins(&file), expected, "{ids:?}");
    }
}

/// The range of an image runs from its first feature to its last, across blocks
/// and over other images' features between them. It is empty for an image with
/// no features and a row past the table, and there is none without sources. The
/// first call reads each block once, counting its features, and no later call
/// reads one.
#[test]
fn an_image_s_range_is_read_once_and_holds_all_its_features() {
    use sfmtool_progress::Event;
    use std::sync::Mutex;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ranges.kdf");
    write_features_of(&path, &[0, 0, 0, 3, 1, 3, 1, 1, 1, 4], 5, 4);
    let file = KdfFile::<u8>::open(&path, roomy()).unwrap();
    assert_eq!(file.io_stats().read_calls, 0);

    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            counts.lock().unwrap().push((done, total, unit.to_string()));
        }
    };
    let progress = Progress::to(&sink);
    let ranges = [0..3, 4..9, 0..0, 3..6, 9..10, 0..0];
    for (image, range) in ranges.into_iter().enumerate() {
        let span = file.image_feature_span(image as u32, &progress).unwrap();
        assert_eq!(span, Some(range), "image {image}");
    }
    assert_eq!(pins(&file), 3);
    assert_eq!(
        *counts.lock().unwrap(),
        [0, 4, 8, 10].map(|done| (done, Some(10), "feature".to_string()))
    );

    let generic = dir.path().join("generic.kdf");
    let data = tiny_u8(&[0, 0, 1, 1, 9, 9]);
    write_kdf(
        &generic,
        &data,
        None,
        &Default::default(),
        &Progress::none(),
    )
    .unwrap();
    let file = KdfFile::<u8>::open(&generic, roomy()).unwrap();
    assert_eq!(file.image_feature_span(0, &Progress::none()).unwrap(), None);
}

/// Threads that ask for a range at the same time, of a file whose cache holds
/// one origin block and no more, read the blocks once between them and all get
/// the answer. While they ask, another thread keeps taking and dropping pins,
/// which the reading thread has to wait for.
#[test]
fn ranges_asked_for_at_once_are_read_once() {
    use std::sync::{mpsc, Arc, Barrier};

    const THREADS: usize = 8;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("at-once.kdf");
    let images: Vec<u32> = (0..64).map(|id| id / 8).collect();
    write_features_of(&path, &images, 8, 8);
    // An origin block is 64 bytes; the largest item is the leaf's chunk, or a
    // descriptor block, which bounds the cache from below.
    let largest = (1..=1 << 20)
        .map(|step| step * 64)
        .find(|&bytes| {
            let options = KdfOpenOptions {
                cache_bytes: bytes,
                ..roomy()
            };
            KdfFile::<u8>::open(&path, options).is_ok()
        })
        .unwrap();
    let options = KdfOpenOptions {
        cache_bytes: largest,
        ..roomy()
    };
    let file = Arc::new(KdfFile::<u8>::open(&path, options).unwrap());
    let start = Arc::new(Barrier::new(THREADS + 1));
    let (send, receive) = mpsc::channel();
    for thread in 0..THREADS as u32 {
        let (file, start, send) = (file.clone(), start.clone(), send.clone());
        std::thread::spawn(move || {
            start.wait();
            let span = file.image_feature_span(thread, &Progress::none());
            send.send((thread, span.unwrap())).unwrap();
        });
    }
    let (pinning, done) = (file.clone(), send);
    std::thread::spawn(move || {
        start.wait();
        for _ in 0..50 {
            pinning.descriptor_block_vectors(0).unwrap();
        }
        done.send((u32::MAX, None)).unwrap();
    });
    for _ in 0..=THREADS {
        let (thread, span) = receive
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("every thread answers");
        if thread != u32::MAX {
            assert_eq!(span, Some(thread * 8..thread * 8 + 8));
        }
    }
    // The 50 of the pinning thread, and the 8 origin blocks once.
    assert_eq!(pins(&file), 50 + 8);
}

/// A first call that is cancelled stops before its next block and keeps
/// nothing, so the next call reads the blocks from the start.
#[test]
fn a_cancelled_read_of_the_ranges_keeps_nothing() {
    use sfmtool_progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cancelled.kdf");
    write_features_of(&path, &[0, 0, 1, 1, 2, 2], 3, 2);
    let file = KdfFile::<u8>::open(&path, roomy()).unwrap();
    let flag = AtomicBool::new(false);
    let cancel = |event: Event<'_>| {
        if matches!(event, Event::Count { .. }) {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let stopped = file.image_feature_span(0, &Progress::to(&cancel).cancelled_by(&flag));
    assert!(
        matches!(stopped, Err(KdfError::Cancelled(_))),
        "{stopped:?}"
    );
    assert_eq!(pins(&file), 1);
    let span = file.image_feature_span(2, &Progress::none()).unwrap();
    assert_eq!(span, Some(4..6));
    assert_eq!(pins(&file), 1 + 3);
}
