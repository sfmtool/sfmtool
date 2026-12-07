// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Status-line text for an `Align to ▸` outcome.
//!
//! The fit behind these numbers is tested where it lives, in
//! `sfmtool-core`'s `analysis::alignment::reconstructions`; what is asserted
//! here is only how the viewer words the result.

use sfmtool_core::analysis::alignment::{AlignWarning, ImagePairing, PointsReport};
use sfmtool_core::Se3Transform;

use super::*;

/// A pairing of `n` images, each by its file hash.
fn by_hash(n: u32) -> ImagePairing {
    ImagePairing {
        pairs: (0..n).map(|i| (i, i)).collect(),
        by_file_hash: n as usize,
        by_name: 0,
        by_name_different_files: Vec::new(),
    }
}

#[test]
fn the_success_message_reads_the_way_the_spec_writes_it() {
    let fit = AlignFit {
        transform: Se3Transform::identity(),
        correspondences: 243,
        inliers: 214,
        rms: 0.0312,
        source: AlignSource::Cameras,
        points: None,
        images: by_hash(243),
    };
    assert_eq!(
        success_message("run_b", "run_a", &fit),
        "Aligned run_b → run_a: 214/243 cameras, RMS 0.031; images paired: 243 by file hash, 0 by name"
    );
}

#[test]
fn a_point_mode_fit_is_reported_in_points() {
    let fit = AlignFit {
        transform: Se3Transform::identity(),
        correspondences: 10_412,
        inliers: 9_988,
        rms: 0.0025,
        source: AlignSource::Points,
        points: Some(PointsReport {
            targets: Vec::new(),
            inlier_share: 0.959,
            normalised_rms: 0.42,
            warnings: Vec::new(),
        }),
        images: by_hash(17),
    };
    assert_eq!(
        success_message("b", "a", &fit),
        "Aligned b → a: 9988/10412 points, weighted RMS 0.003, normalised RMS 0.42; images paired: 17 by file hash, 0 by name"
    );
}

#[test]
fn a_point_fit_with_a_warning_says_so_after_the_pairing() {
    let fit = AlignFit {
        transform: Se3Transform::identity(),
        correspondences: 837,
        inliers: 660,
        rms: 0.41,
        source: AlignSource::Points,
        points: Some(PointsReport {
            targets: Vec::new(),
            inlier_share: 0.789,
            normalised_rms: 2.6,
            warnings: vec![AlignWarning::InlierShare { share: 0.789 }],
        }),
        images: by_hash(48),
    };
    assert_eq!(
        success_message("broken", "gt", &fit),
        concat!(
            "Aligned broken → gt: 660/837 points, weighted RMS 0.410, normalised RMS 2.60; ",
            "images paired: 48 by file hash, ",
            "0 by name; warning: only 79% of the point correspondences fit the transform ",
            "(warning below 85%): part of one reconstruction may be placed wrongly or its poses ",
            "may not have converged, and the transform may describe only the rest"
        )
    );
}

#[test]
fn the_failure_message_names_both_nodes_and_the_reason() {
    assert_eq!(
        failure_message("run_b", "run_a", "the two reconstructions share no images"),
        "Align run_b → run_a failed: the two reconstructions share no images"
    );
}

#[test]
fn the_success_message_counts_the_name_pairs_of_different_files() {
    let fit = AlignFit {
        transform: Se3Transform::identity(),
        correspondences: 12,
        inliers: 10,
        rms: 0.02,
        source: AlignSource::Cameras,
        points: None,
        images: ImagePairing {
            pairs: (0..12).map(|i| (i, i)).collect(),
            by_file_hash: 9,
            by_name: 3,
            by_name_different_files: vec![(10, 10), (11, 11)],
        },
    };
    assert_eq!(
        success_message("b", "a", &fit),
        "Aligned b → a: 10/12 cameras, RMS 0.020; images paired: 9 by file hash, 3 by name, 2 of them different files"
    );
}
