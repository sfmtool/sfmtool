// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A report of Fill Surface Gaps with more fill-ins than the scene of
//! `gap_scene.rs` gives, for the tests that read one.
//!
//! The tests of the op here and those of its MCP tools read this one file.

use sfmtool_core::bench::{
    FillIn, FillInDrop, FillOutcome, FillSite, FillSurfaceGapsReport, SiteRefusals,
    SurfaceAgreement,
};

/// A site between `a` and `b`, accepted as `point` with agreements `z`, or
/// dropped.
fn site(a: u32, b: u32, outcome: Result<(u32, [Option<f32>; 2]), FillInDrop>) -> FillSite {
    FillSite {
        neighbours: [a, b],
        centre: [0.0; 3],
        half_extent: 0.25,
        gap_px: 0.1,
        outcome: match outcome {
            Ok((point, z)) => FillOutcome::Accepted(FillIn {
                point,
                views: 4,
                added_by_search: 0,
                included_share: 0.9,
                moved_half_extents: 0.1,
                agreement: z.map(|z| {
                    z.map(|z| SurfaceAgreement {
                        parallax_px: z * 0.15,
                        z,
                        texels: 100,
                    })
                }),
            }),
            Err(drop) => FillOutcome::Dropped(drop),
        },
    }
}

/// A report of four fill-ins and three dropped sites, with refusals of three
/// kinds, of a run whose bar is `noise_bar_sigmas`.
pub(crate) fn mixed_report(noise_bar_sigmas: f64) -> FillSurfaceGapsReport {
    let sites = vec![
        site(0, 1, Ok((10, [Some(0.5), Some(-1.0)]))),
        site(
            1,
            2,
            Err(FillInDrop::NotConverged {
                moved_half_extents: 0.2,
            }),
        ),
        site(2, 3, Ok((11, [Some(-4.3), Some(0.2)]))),
        site(3, 4, Ok((12, [None, None]))),
        site(
            4,
            5,
            Err(FillInDrop::TooFewViews {
                views: 2,
                needed: 3,
            }),
        ),
        site(5, 6, Ok((13, [None, Some(2.0)]))),
        site(
            6,
            7,
            Err(FillInDrop::NotConverged {
                moved_half_extents: 0.3,
            }),
        ),
    ];
    FillSurfaceGapsReport {
        points_at_infinity: 2,
        unmeasured_points: 1,
        candidate_pairs: 16,
        refusals: SiteRefusals {
            too_close: 5,
            depth_edge: 3,
            crease: 1,
            ..Default::default()
        },
        ..FillSurfaceGapsReport::of_sites(sites, noise_bar_sigmas)
    }
}
