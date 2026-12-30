// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The texel-level shaping of a measured surface's membership, on stated
//! masks with no render: the membrane fill, the anchoring on the measured
//! centre component, the main piece and whether it holds or surrounds the
//! centre, the neck cut and the small holes.

use super::*;

const R: usize = 24;

/// The mask that holds the texels `x0..x1` by `y0..y1`.
fn block(x0: usize, x1: usize, y0: usize, y1: usize) -> Vec<bool> {
    (0..R * R)
        .map(|i| (x0..x1).contains(&(i % R)) && (y0..y1).contains(&(i / R)))
        .collect()
}

fn or(a: &[bool], b: &[bool]) -> Vec<bool> {
    a.iter().zip(b).map(|(x, y)| *x || *y).collect()
}

fn centre_at(r: usize) -> Vec<usize> {
    centre_texels(r)
        .into_iter()
        .map(|(y, x)| y * r + x)
        .collect()
}

fn centre() -> Vec<usize> {
    centre_at(R)
}

/// The mask of the texels of an `r × r` grid whose centre, in half texels
/// from the patch centre, `inside` accepts.
fn mask_of(r: usize, inside: impl Fn(i64, i64) -> bool) -> Vec<bool> {
    let from_centre = |v: usize| 2 * v as i64 + 1 - r as i64;
    (0..r * r)
        .map(|i| inside(from_centre(i % r), from_centre(i / r)))
        .collect()
}

#[test]
fn the_membrane_fill_is_linear_between_two_held_edges_and_leaves_an_unreached_texel_unset() {
    let mut heights = vec![f64::NAN; R * R];
    let mut fixed = vec![false; R * R];
    for y in 0..R {
        heights[y * R] = 0.0;
        heights[y * R + R - 1] = 0.46;
        fixed[y * R] = true;
        fixed[y * R + R - 1] = true;
    }
    // The last row is cut off from the rest of the domain by an excluded row.
    let mut domain = vec![true; R * R];
    for x in 0..R {
        domain[(R - 2) * R + x] = false;
    }
    let mut cut = fixed.clone();
    for x in 0..R {
        cut[(R - 1) * R + x] = false;
    }
    membrane_fill(&mut heights, &cut, &domain, R);
    for y in 0..R - 2 {
        for x in 0..R {
            let want = 0.46 * x as f64 / (R - 1) as f64;
            assert!(
                (heights[y * R + x] - want).abs() < 1e-6,
                "{x} {y}: {}",
                heights[y * R + x]
            );
        }
    }
    assert!((R * (R - 1)..R * R).all(|i| heights[i].is_nan()));
}

#[test]
fn a_block_joined_by_a_neck_one_texel_wide_is_cut_and_one_two_wide_is_not() {
    let body = block(4, 16, 4, 20);
    let far = block(19, 24, 4, 12);
    let thin = or(&or(&body, &far), &block(16, 19, 8, 9));
    let kept = cut_necks(&thin, &centre(), R);
    assert!(body.iter().zip(&kept).all(|(b, k)| !b || *k));
    assert!(far.iter().zip(&kept).all(|(f, k)| !f || !*k));
    // The neck's first texel stays: it is within reach of the body.
    assert!(kept[8 * R + 16]);
    let wide = or(&or(&body, &far), &block(16, 19, 8, 10));
    assert_eq!(cut_necks(&wide, &centre(), R), wide);
}

#[test]
fn a_surface_too_thin_for_the_square_is_left_as_it_is() {
    let line = block(0, R, 11, 12);
    assert_eq!(cut_necks(&line, &centre(), R), line);
}

/// [`keep`] of `member` with `measured` as the measured texels, on a grid of
/// `r` texels a side.
fn kept_at(member: &[bool], measured: &[bool], r: usize) -> Option<Vec<bool>> {
    let label = components(measured, r);
    let centre = centre_at(r);
    let centre_labels: Vec<usize> = centre
        .iter()
        .filter(|&&i| measured[i])
        .map(|&i| label[i])
        .collect();
    keep(member, measured, &label, &centre_labels, &centre, r)
}

/// [`kept_at`] at [`R`], of texels that give a surface.
fn kept(member: &[bool], measured: &[bool]) -> Vec<bool> {
    kept_at(member, measured, R).expect("a main piece that holds the centre")
}

#[test]
fn a_measured_piece_cut_off_from_the_centre_stays_out_with_the_members_nearer_it() {
    let body = block(6, 18, 6, 18);
    let piece = block(20, 24, 0, 4);
    let measured = or(&body, &piece);
    // Every texel is a member: the texels brought back join the piece to the
    // body.
    let all = vec![true; R * R];
    let kept = kept(&all, &measured);
    assert!(piece.iter().zip(&kept).all(|(p, k)| !p || !*k));
    assert!(body.iter().zip(&kept).all(|(b, k)| !b || *k));
    // Nearer the piece than the body: out; nearer the body: in.
    assert!(!kept[R + 19]);
    assert!(kept[12 * R + 2]);
    assert!(kept[23 * R + 23]);
}

/// The views disagree over a region around the centre and agree everywhere
/// around it: the surface is the piece around it with the measured centre
/// texels as an island, and no texel between the two is filled in, also where
/// each excluded texel beside the island would be a small hole of its own.
#[test]
fn a_main_piece_around_an_unjoined_centre_is_kept_with_the_centre_as_an_island() {
    for r in [12, 13, 24, 25] {
        let everywhere = vec![true; r * r];
        let centre = mask_of(r, |x, y| {
            x.abs() <= 1 && y.abs() <= 1 && (r % 2 == 0 || x == 0 && y == 0)
        });
        assert_eq!(
            centre.iter().filter(|&&c| c).count(),
            centre_at(r).len(),
            "R {r}"
        );
        // A square hole of at least a texel around the centre texels, and the
        // least hole, the texels that share an edge with a centre texel.
        let wide = mask_of(r, |x, y| x.abs().max(y.abs()) > 4);
        let reach = if r % 2 == 0 { 3 } else { 2 };
        let least = mask_of(r, |x, y| {
            x.abs() > reach || y.abs() > reach || x.abs().min(y.abs()) > (reach - 1) / 2
        });
        for main in [wide, least] {
            assert!(centre_at(r).iter().all(|&i| !main[i]), "R {r}");
            let kept = kept_at(&main, &everywhere, r).expect("surrounded");
            assert_eq!(kept, or(&main, &centre), "R {r}");
            assert!(kept.iter().any(|k| !k), "R {r}: the hole stays open");
        }
    }
}

/// A main piece to one side of the centre gives no surface, and neither does
/// one whose texels leave a gap of exactly half a turn around the centre; one
/// more texel past the half turn closes the gap to less, and gives one.
#[test]
fn a_main_piece_that_leaves_half_a_turn_open_gives_no_surface() {
    for r in [12, 13, 24, 25] {
        let everywhere = vec![true; r * r];
        let last = r as i64 - 1;
        let away = |x: i64, y: i64| x.abs().max(y.abs()) > 4;
        let left = mask_of(r, |x, _| x < -4);
        assert_eq!(kept_at(&left, &everywhere, r), None, "R {r}: left");
        // The texels on one side of the line through opposite corners and on
        // it: the two ends of the line are exactly half a turn apart.
        let half = mask_of(r, |x, y| x + y <= 0 && away(x, y));
        assert!(half[r - 1] && half[(r - 1) * r], "R {r}: both ends");
        assert_eq!(kept_at(&half, &everywhere, r), None, "R {r}: half a turn");
        let past = or(&half, &mask_of(r, |x, y| x == last && y == 2 - last));
        let kept = kept_at(&past, &everywhere, r).expect("less than half a turn open");
        assert!(past.iter().zip(&kept).all(|(p, k)| !p || *k), "R {r}");
    }
    // At an odd resolution also along the centre row.
    for r in [13, 25] {
        let everywhere = vec![true; r * r];
        let last = r as i64 - 1;
        let half = mask_of(r, |x, y| y <= 0 && x.abs().max(y.abs()) > 4);
        assert_eq!(kept_at(&half, &everywhere, r), None, "R {r}");
        let past = or(&half, &mask_of(r, |x, y| x == last && y == 2));
        assert!(kept_at(&past, &everywhere, r).is_some(), "R {r}");
    }
}

#[test]
fn the_largest_piece_is_kept_and_of_two_equal_ones_the_one_that_holds_the_centre() {
    for r in [24, 25] {
        let everywhere = vec![true; r * r];
        let count = |m: &[bool]| m.iter().filter(|&&b| b).count();
        let last = r as i64 - 1;
        // A strip with the centre, and one of the same size to its left, with
        // columns of non-members between them.
        let width = if r % 2 == 0 { 3 } else { 2 };
        let middle = mask_of(r, |x, _| x.abs() <= width);
        let side = mask_of(r, |x, _| x < -last + 2 * (width + 1));
        assert_eq!(count(&middle), count(&side), "R {r}");
        let two = or(&middle, &side);
        assert_eq!(kept_at(&two, &everywhere, r), Some(middle.clone()), "R {r}");
        // One texel more on the side makes it the main piece, and it does not
        // surround the centre.
        let more = or(
            &two,
            &mask_of(r, |x, y| x == -last + 2 * (width + 1) && y == -last),
        );
        assert_eq!(kept_at(&more, &everywhere, r), None, "R {r}");
        // With one texel fewer, a side piece is dropped as before.
        let fewer: Vec<bool> = (two.iter().zip(mask_of(r, |x, y| x == -last && y == -last)))
            .map(|(&t, corner)| t && !corner)
            .collect();
        assert_eq!(kept_at(&fewer, &everywhere, r), Some(middle), "R {r}");
    }
}

/// The neck cut of a main piece that holds no centre texel keeps the largest
/// piece of the opening, and the centre must be surrounded by what the cut
/// leaves.
#[test]
fn the_neck_cut_of_a_main_piece_without_the_centre_keeps_its_largest_part() {
    let everywhere = vec![true; R * R];
    let island = block(11, 13, 11, 13);
    // A frame three texels wide and, inside it, a block joined to it by a
    // link one texel wide.
    let frame: Vec<bool> = block(3, 21, 3, 21).iter().map(|b| !b).collect();
    let lump = block(5, 8, 5, 8);
    let main = or(&or(&frame, &lump), &block(3, 5, 6, 7));
    let kept = kept(&main, &everywhere);
    // The link's first texel stays: it is within reach of the frame.
    assert_eq!(kept, or(&or(&frame, &island), &block(3, 4, 6, 7)));
    // A block to the left of the centre, closed around it only by a link one
    // texel wide: the link is cut, and what is left lies to one side.
    let body = block(0, 9, 0, R);
    let link = or(
        &or(&block(9, R, 0, 1), &block(9, R, R - 1, R)),
        &block(R - 1, R, 0, R),
    );
    let closed = or(&body, &link);
    assert!(surrounds_centre(&closed, R));
    assert_eq!(kept_at(&closed, &everywhere, R), None);
}

/// A large main piece joined to a small part around the centre by a link one
/// texel wide: the cut keeps the large part, not the centre's. Where that part
/// surrounds the centre it is the surface, with the centre texels as an
/// island; where it lies to one side there is none, also where the centre
/// lies on the link itself, which no square of the opening fits in.
#[test]
fn a_main_piece_joined_to_the_centre_by_a_thin_link_is_kept_without_the_centres_part() {
    let everywhere = vec![true; R * R];
    let island = block(11, 13, 11, 13);
    let part = block(10, 14, 10, 14);
    let frame: Vec<bool> = block(5, 19, 5, 19).iter().map(|b| !b).collect();
    let around = or(&or(&frame, &part), &block(14, 19, 12, 13));
    // The link's texel beside the frame stays: it is within reach of it.
    assert_eq!(
        kept(&around, &everywhere),
        or(&or(&frame, &island), &block(18, 19, 12, 13))
    );
    let body = block(0, 8, 0, R);
    let beside = or(&or(&body, &part), &block(8, 10, 12, 13));
    assert_eq!(kept_at(&beside, &everywhere, R), None);
    let on_the_link = or(&body, &block(8, 16, 12, 13));
    assert_eq!(kept_at(&on_the_link, &everywhere, R), None);
}

/// Of two equal parts of the main piece joined by a link one texel wide, the
/// cut keeps the one that holds the centre, though the other comes first in
/// texel order.
#[test]
fn the_neck_cut_keeps_the_centres_part_of_two_equal_ones() {
    let part = block(10, 14, 10, 14);
    let other = block(10, 14, 2, 6);
    let main = or(&or(&part, &other), &block(12, 13, 6, 10));
    assert_eq!(
        kept(&main, &vec![true; R * R]),
        or(&part, &block(12, 13, 9, 10))
    );
}

/// A kept piece with no height of its own, which only a piece apart from the
/// centre can be, keeps the candidate surface's heights; a kept texel beside
/// a held one is filled from it.
#[test]
fn a_kept_piece_with_no_held_height_keeps_the_candidates() {
    let near = block(10, 14, 10, 14);
    let apart = block(0, 4, 0, 4);
    let kept = or(&near, &apart);
    let mut held = vec![f64::NAN; R * R];
    held[11 * R + 11] = 0.25;
    let candidate: Vec<f64> = (0..R * R).map(|i| i as f64 * 1e-3).collect();
    let filled = fill_kept(held, &kept, &candidate, R);
    for i in 0..R * R {
        if near[i] {
            assert!((filled[i] - 0.25).abs() < 1e-6, "texel {i}: {}", filled[i]);
        } else if apart[i] {
            assert_eq!(filled[i], candidate[i], "texel {i}");
        } else {
            assert!(filled[i].is_nan(), "texel {i}");
        }
    }
}

#[test]
fn an_enclosed_hole_of_four_texels_is_filled_and_one_of_five_or_on_the_edge_is_not() {
    let mut member = vec![true; R * R];
    let four = block(3, 5, 3, 5);
    let five = or(&block(16, 19, 4, 5), &block(17, 18, 3, 6));
    let notch = block(0, 2, 18, 20);
    for (i, m) in member.iter_mut().enumerate() {
        if four[i] || five[i] || notch[i] {
            *m = false;
        }
    }
    assert_eq!(five.iter().filter(|&&b| b).count(), 5);
    let kept = kept(&member, &member);
    assert!(four.iter().zip(&kept).all(|(h, k)| !h || *k));
    assert!(five.iter().zip(&kept).all(|(h, k)| !h || !*k));
    assert!(notch.iter().zip(&kept).all(|(h, k)| !h || !*k));
}

#[test]
fn a_measured_centre_texel_met_only_at_a_corner_is_kept_through_the_neck_cut() {
    // The body holds centre texel (11, 11); centre texel (12, 12) meets it
    // only at a corner.
    let mut measured = block(0, 12, 0, 12);
    measured[12 * R + 12] = true;
    let corner = kept(&measured, &measured);
    assert!(corner[11 * R + 11]);
    assert!(corner[12 * R + 12]);
    // And one on a spur one texel wide.
    let mut spur = block(0, 12, 0, 12);
    for x in 12..16 {
        spur[12 * R + x] = true;
    }
    let spurred = kept(&spur, &spur);
    assert!(spurred[12 * R + 12]);
}

#[test]
fn the_scrambles_keep_the_views_apart_and_no_scramble_repeats_another() {
    for r in [8usize, 12, 24] {
        for views in [2usize, 3, 5, 8, 13, 17, 36, 37, 55, 64] {
            let g = lattice_side(views);
            // The least gap, along one axis on the torus, between two of the
            // lattice's rounded shifts: what two views in different slots
            // are kept apart by.
            let shifts: Vec<usize> = (0..g)
                .map(|i| ((i as f64 * r as f64 / g as f64).round() as usize) % r)
                .collect();
            let apart = (0..g)
                .flat_map(|i| (i + 1..g).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let d = shifts[i].abs_diff(shifts[j]);
                    d.min(r - d)
                })
                .min()
                .expect("two or more slots a side");
            assert!(
                apart >= (r / g).saturating_sub(1) && apart >= 1,
                "R {r}, {views} views"
            );
            let draws = scramble_slots(views);
            let expected = if views == 2 { 3 } else { NULL_DRAWS };
            assert_eq!(draws.len(), expected, "{views} views");
            // Each view's render holds its own texel index, so the scramble
            // says where each texel's value came from.
            let shifted: Vec<Vec<Vec<usize>>> = draws
                .iter()
                .map(|slots| {
                    slots
                        .iter()
                        .map(|&slot| {
                            let v = ViewRender {
                                z: (0..r * r).map(|i| i as f32).collect(),
                                seen: vec![true; r * r],
                            };
                            let z = scrambled(&v, slot, g, r).z;
                            z.into_iter().map(|x| x as usize).collect()
                        })
                        .collect()
                })
                .collect();
            let along = |p: usize, q: usize| {
                let d = p.abs_diff(q);
                d.min(r - d)
            };
            let gap = |a: usize, b: usize| along(a % r, b % r).max(along(a / r, b / r));
            for (draw, views_of) in shifted.iter().enumerate() {
                for (j, a) in views_of.iter().enumerate() {
                    for (k, b) in views_of.iter().enumerate().skip(j + 1) {
                        for (i, (&p, &q)) in a.iter().zip(b).enumerate() {
                            assert!(
                                gap(p, q) >= apart,
                                "R {r}, {views} views, draw {draw}: {j} and {k} at {i}"
                            );
                        }
                    }
                }
            }
            // No scramble is a translation of another: the views' sources
            // relative to view 0's differ at some texel.
            for a in 0..shifted.len() {
                for b in a + 1..shifted.len() {
                    let relative = |d: &Vec<Vec<usize>>, k: usize| {
                        let (p, q) = (d[0][0], d[k][0]);
                        ((q % r + r - p % r) % r, (q / r + r - p / r) % r)
                    };
                    assert!(
                        (1..views).any(|k| relative(&shifted[a], k) != relative(&shifted[b], k)),
                        "R {r}, {views} views: draws {a} and {b} repeat"
                    );
                }
            }
        }
    }
}

#[test]
fn a_texel_is_a_member_by_colour_where_fewer_than_half_of_its_views_are_flagged() {
    // Three views compared everywhere but the last texel, which one view
    // reads alone; one view flagged over the first row, two over the
    // second.
    let row = |y: usize| block(0, R, y, y + 1);
    let last = block(R - 1, R, R - 1, R);
    let everywhere: Vec<bool> = last.iter().map(|&l| !l).collect();
    let view = |flag: Vec<bool>, compared: Vec<bool>| Some(SurfaceFlags { flag, compared });
    let flags = vec![
        view(or(&row(0), &row(1)), vec![true; R * R]),
        view(row(1), everywhere.clone()),
        view(vec![false; R * R], everywhere),
        // A view the test does not judge says nothing.
        None,
    ];
    let measured = block(0, R, 0, 3);
    let member = members_by_colour(&flags, R, &measured);
    for i in 0..R * R {
        // One of three flagged: a member. Two of three: not. Read by one
        // view: not.
        let expected = !row(1)[i] && !last[i];
        assert_eq!(member[i], expected, "texel {i}");
    }
    // With no view compared anywhere the reading says nothing, and the
    // measured texels are the members.
    let silent = vec![view(vec![false; R * R], vec![false; R * R]), None];
    assert_eq!(members_by_colour(&silent, R, &measured), measured);
    // Two views that differ at a texel have no colour in common there.
    let two = vec![
        view(row(0), vec![true; R * R]),
        view(vec![false; R * R], vec![true; R * R]),
    ];
    let member = members_by_colour(&two, R, &measured);
    assert!((0..R * R).all(|i| member[i] != row(0)[i]));
}

#[test]
fn a_view_flagged_over_the_limit_is_named_and_judged_on_the_geometry_alone() {
    let observed = |image: u32, reference: bool| ObservedImage {
        image,
        reference,
        keypoint: None,
    };
    let observations = [
        observed(3, false),
        observed(5, false),
        observed(7, true),
        observed(9, false),
    ];
    // Of 576 texels compared, a view may be flagged at 190 and stay under a
    // third; 193 is over it. A view compared at no texel, and one the test
    // does not judge, are not over the limit.
    let flagged = |count: usize, compared: usize| {
        Some(SurfaceFlags {
            flag: (0..R * R).map(|i| i < count).collect(),
            compared: (0..R * R).map(|i| i < compared).collect(),
        })
    };
    let flags = [flagged(190, 576), flagged(193, 576), flagged(0, 0), None];
    let policy = FlaggedViewPolicy::STRICT;
    assert_eq!(
        policy.over_limit_images(&observations, &flags, true),
        vec![5]
    );
    // On a flat square the limit is a half: neither is over it.
    assert!(policy
        .over_limit_images(&observations, &flags, false)
        .is_empty());
    let flat = [flagged(288, 576), flagged(289, 576), None, None];
    assert_eq!(
        policy.over_limit_images(&observations, &flat, false),
        vec![5]
    );
    // The view over the limit, the stored bitmap's reference and a view
    // left out of the fit are judged on the geometry alone; another view is
    // not.
    let alone: Vec<bool> = (observations.iter())
        .map(|o| geometry_alone(o, &[5], &[9]))
        .collect();
    assert_eq!(alone, [false, true, true, true]);
}
