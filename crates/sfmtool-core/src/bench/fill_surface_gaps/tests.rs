// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The pieces of filling surface gaps that need no scene: the rule for a
//! patch being in a site's gap, the images two tracks share, a texel's
//! place, and the names of the drops. The runs over a scene are in
//! `bench/tests/fill_surface_gaps.rs`.

use nalgebra::Vector3;
use sfmtool_params::serde_json::json;
use sfmtool_params::Values;

use super::sites::{covers, shared, texel_coordinates, Site};
use super::{
    on_its_site, FillIn, FillInDrop, FillInDropCounts, FillOutcome, FillSite,
    FillSurfaceGapsReport, SiteRefusals, SurfaceAgreement,
};

/// A centre covers a site within one half-extent across the site's normal
/// and two along it, and at exactly either distance it does not.
#[test]
fn a_centre_covers_a_site_inside_its_gap_only() {
    let site = Vector3::new(1.0, 2.0, 3.0);
    let normal = Vector3::z();
    let half = 0.5;
    let at = |across: f64, along: f64| {
        covers(
            &(site + Vector3::new(across * half, 0.0, along * half)),
            &site,
            &normal,
            half,
        )
    };
    assert!(at(0.0, 0.0));
    assert!(at(0.99, 0.0) && at(-0.99, 1.99) && at(0.0, -1.99));
    assert!(!at(1.0, 0.0) && !at(1.01, 0.0));
    assert!(!at(0.0, 2.0) && !at(0.0, -2.01));
    // Across the normal in any direction.
    assert!(!covers(
        &(site + Vector3::new(0.4, 0.4, 0.0)),
        &site,
        &normal,
        half
    ));
}

/// A fill-in whose centre settled in its site's gap is accepted with how far
/// it moved, and one that settled a half-extent across the site's normal, or
/// two along it, is dropped as moved off its site.
#[test]
fn a_fill_in_that_settled_outside_its_gap_is_dropped() {
    let site = Site {
        neighbours: [0, 1],
        centre: Vector3::new(1.0, 2.0, 3.0),
        normal: Vector3::z(),
        half_extent: 0.5,
        images: vec![0, 1],
        gap_px: 0.0,
    };
    let settled = |across: f64, along: f64| {
        on_its_site(
            &(site.centre + Vector3::new(across * 0.5, 0.0, along * 0.5)),
            &site,
        )
    };
    assert_eq!(settled(0.0, 0.0), Ok(0.0));
    let moved = settled(0.6, 0.8).expect("in the gap");
    assert!((moved - 1.0).abs() < 1e-12, "{moved}");
    assert_eq!(
        settled(1.5, 0.0),
        Err(FillInDrop::MovedOffSite {
            moved_half_extents: 1.5
        })
    );
    assert!(matches!(
        settled(0.0, -2.5),
        Err(FillInDrop::MovedOffSite { moved_half_extents }) if (moved_half_extents - 2.5).abs() < 1e-12
    ));
}

#[test]
fn shared_images_are_those_in_both_lists() {
    assert_eq!(shared(&[0, 2, 3, 7], &[1, 2, 7, 9]), [2, 7]);
    assert_eq!(shared(&[0, 1], &[2, 3]), [0u32; 0]);
    assert_eq!(shared(&[], &[2, 3]), [0u32; 0]);
}

/// Row 0 is at `t = +1`, and `s` grows with the column.
#[test]
fn a_texel_centre_is_half_a_texel_inside_its_edge() {
    assert_eq!(texel_coordinates(0, 0, 4), (-0.75, 0.75));
    assert_eq!(texel_coordinates(3, 3, 4), (0.75, -0.75));
    assert_eq!(texel_coordinates(1, 2, 4), (0.25, 0.25));
}

/// Every drop has one of the listed names, each its own, and a report counts
/// its drops by them.
#[test]
fn every_drop_is_named_and_counted_by_its_name() {
    let drops = [
        FillInDrop::Step {
            step: "fit",
            reason: "the rays do not meet".into(),
        },
        FillInDrop::NoFinitePosition,
        FillInDrop::NotConverged {
            moved_half_extents: 0.2,
        },
        FillInDrop::TooFewViews {
            views: 2,
            needed: 3,
        },
        FillInDrop::NotLocalizable {
            median_radius_px: 3.0,
        },
        FillInDrop::MaskTooSmall {
            included_share: 0.25,
        },
        FillInDrop::MovedOffSite {
            moved_half_extents: 1.5,
        },
    ];
    let names: Vec<&str> = drops.iter().map(FillInDrop::name).collect();
    assert_eq!(
        names,
        FillInDropCounts::default().named().map(|(name, _)| name)
    );
    for drop in &drops {
        assert!(!drop.to_string().is_empty());
    }
    assert!(drops[0].to_string().contains("the rays do not meet"));
    assert!(drops[3].to_string().contains("2 observations"));

    let agreement = |z: f32| {
        Some(SurfaceAgreement {
            parallax_px: 0.1 * z,
            z,
            texels: 100,
        })
    };
    let fill_in = |point: u32, agreement| FillIn {
        point,
        views: 4,
        added_by_search: 0,
        included_share: 1.0,
        moved_half_extents: 0.0,
        agreement,
    };
    let site = |outcome| FillSite {
        neighbours: [0, 1],
        centre: [0.0; 3],
        half_extent: 1.0,
        gap_px: 0.0,
        outcome,
    };
    let mut sites: Vec<FillSite> = drops
        .iter()
        .map(|drop| site(FillOutcome::Dropped(drop.clone())))
        .collect();
    sites.push(site(FillOutcome::Dropped(FillInDrop::NoFinitePosition)));
    sites.push(site(FillOutcome::Accepted(fill_in(
        9,
        [agreement(-0.5), agreement(2.0)],
    ))));
    sites.push(site(FillOutcome::Accepted(fill_in(
        10,
        [agreement(4.0), agreement(-1.0)],
    ))));
    sites.push(site(FillOutcome::Accepted(fill_in(
        11,
        [None, agreement(0.1)],
    ))));
    let refusals = SiteRefusals {
        dissimilar_size: 1,
        too_close: 2,
        too_few_shared_images: 3,
        too_few_edge_texels: 4,
        depth_edge: 5,
        crease: 6,
        covered: 7,
        next_to_site: 8,
    };
    assert_eq!(refusals.total(), 36);
    let report = FillSurfaceGapsReport {
        points_at_infinity: 0,
        unmeasured_points: 0,
        candidate_pairs: 36 + sites.len(),
        refusals,
        ..FillSurfaceGapsReport::of_sites(sites.clone(), 3.0)
    };
    assert_eq!((report.accepted, report.dropped), (3, 8));
    for (name, count) in report.drops.named() {
        let expected = if name == "no_finite_position" { 2 } else { 1 };
        assert_eq!(count, expected, "{name}");
    }
    // A fill-in with an agreement missing agrees with neither bar.
    assert_eq!(report.agreeing_with_both, 1);
    let looser = FillSurfaceGapsReport::of_sites(sites, 5.0);
    assert_eq!(looser.agreeing_with_both, 2);
    let worst: Vec<Option<f32>> = report
        .fill_ins()
        .map(|(_, fill_in)| fill_in.worst_abs_z())
        .collect();
    assert_eq!(worst, [Some(2.0), Some(4.0), Some(0.1)]);
    assert_eq!(fill_in(0, [None, None]).worst_abs_z(), None);
    let worst = (report.worst_first().into_iter()).map(|(_, fill_in)| fill_in.point);
    assert_eq!(worst.collect::<Vec<_>>(), [10, 9, 11]);

    // The values name a drop and give its sentence, and hold a fill-in's
    // measurements.
    let values = report.to_value();
    FillSurfaceGapsReport::schema()
        .check_values(&values)
        .unwrap();
    assert_eq!(values["drops"]["no_finite_position"], 2);
    let outcome = |k: usize| values["sites"][k]["outcome"].clone();
    assert_eq!(
        outcome(3),
        json!({
            "kind": "dropped",
            "drop": "too_few_views",
            "reason": "2 observations are in, and 3 are needed",
        })
    );
    assert_eq!(outcome(10)["kind"], "accepted");
    assert_eq!(outcome(10)["point"], 11);
    assert_eq!(outcome(10)["agreement"][0], json!(null));
    assert_eq!(outcome(10)["agreement"][1]["z"], json!(0.1));
}
