// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bins, their names and what the pointer does on them. What the panels
//! put in them is tested with the panels.

use super::*;

/// Values `0, 1, …, 8`: nine values aim for three bins, the spread of 8 over
/// three is nearest 2 on the ladder, and the bins run from the step below the
/// lower two-standard-deviation bound to the step past the upper one.
#[test]
fn the_bins_are_round_and_hold_every_value() {
    let values: Vec<(usize, f64)> = (0..9).map(|i| (i, i as f64)).collect();
    let histogram = Histogram::new(values, 4.0, [-1.16, 9.16]);
    assert_eq!(histogram.edges, [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
    assert_eq!(histogram.counts(), [0, 2, 2, 2, 2, 1]);
    // A value on an edge is in the bin above it, and a bin is ordered by
    // value.
    assert_eq!(histogram.bins[3], [(4, 4.0), (5, 5.0)]);
    assert_eq!(histogram.bins[5], [(8, 8.0)]);
    // The nearest step on a log scale, not the next one up.
    assert_eq!(nearest_step(2.04), 2.0);
    assert_eq!(nearest_step(3.3), 5.0);
    assert_eq!(nearest_step(0.0012), 0.001);
    // A hundred values aim for ten bins, every edge a multiple of the step.
    let many: Vec<f64> = (0..100).map(|i| (i as f64 * 0.37).sin() * 3.0).collect();
    let edges = bin_edges(&many, [-4.5, 4.5]);
    let step = edges[1] - edges[0];
    assert_eq!(step, 0.5, "{edges:?}");
    for edge in &edges {
        assert!(
            (edge / step - (edge / step).round()).abs() < 1e-9,
            "{edges:?}"
        );
    }
    assert!(
        edges[0] <= -4.5 && *edges.last().unwrap() > 4.5,
        "{edges:?}"
    );
}

/// The bounds of a bin, both included, are its edges where they hold the same
/// items, its own largest value where its upper edge is the next bin's
/// smallest, and open past an end bin.
#[test]
fn a_bins_inclusive_bounds_hold_its_items_alone() {
    let values = [0.1, 0.3, 0.5, 0.7, 1.2];
    let histogram = Histogram::new(values.into_iter().enumerate().collect(), 0.5, [f64::NAN; 2]);
    assert_eq!(histogram.edges, [0.0, 0.5, 1.0, 1.5]);
    let bounds = |k| histogram.inclusive_bounds(k);
    assert_eq!(bounds(0), Some([Some(0.0), Some(0.3)]));
    assert_eq!(bounds(1), Some([Some(0.5), Some(1.0)]));
    assert_eq!(bounds(2), Some([Some(1.0), Some(1.5)]));
    assert_eq!(bounds(3), None);
    // Edges at 0.15 and 0.45 print as they are, and no value of an empty bin
    // bounds it.
    let one = Histogram::new(vec![(4, 0.3)], 0.3, [0.3, 0.3]);
    let [Some(lo), Some(hi)] = one.inclusive_bounds(0).unwrap() else {
        panic!("a bin that is not an end bin is bounded")
    };
    assert!(lo < 0.3 && hi > 0.3, "{lo} {hi}");
    let gap = Histogram::new(vec![(0, 0.0), (1, 10.0)], 5.0, [f64::NAN; 2]);
    assert_eq!(gap.counts()[1], 0);
    assert_eq!(gap.inclusive_bounds(1), None);

    // Five hundred values in 0 to 1 and one far past each end.
    let near = (0..500).map(|i| (i, i as f64 / 500.0));
    let far = near.chain([(500, -50.0), (501, 50.0)]).collect();
    let far = Histogram::new(far, 0.5, [f64::NAN; 2]);
    assert_eq!(far.ends, [true, true]);
    for k in 0..far.bins.len() {
        let Some([lo, hi]) = far.inclusive_bounds(k) else {
            continue;
        };
        assert_eq!(lo.is_none(), k == 0);
        assert_eq!(hi.is_none(), k + 1 == far.bins.len());
        let kept =
            |(_, v): &&(usize, f64)| lo.is_none_or(|lo| *v >= lo) && hi.is_none_or(|hi| *v <= hi);
        let held: Vec<_> = far.bins.iter().flatten().filter(kept).copied().collect();
        assert_eq!(held, far.bins[k], "bin {k}");
    }
}

/// Two images still bin apart, and values that are all equal, a single
/// image's among them, make one bin centred on the value.
#[test]
fn few_and_equal_values_still_bin() {
    let two = Histogram::new(vec![(0, -1.0), (1, 1.0)], 0.0, [-2.0, 2.0]);
    assert_eq!(two.edges, [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]);
    assert_eq!(two.counts(), [0, 1, 0, 1, 0]);

    let zeros = Histogram::new(vec![(0, 0.0), (1, 0.0), (2, 0.0)], 0.0, [0.0, 0.0]);
    assert_eq!(zeros.edges, [-0.5, 0.5]);
    assert_eq!(zeros.counts(), [3]);

    let one = Histogram::new(vec![(4, 0.003)], 0.003, [0.003, 0.003]);
    assert_eq!(one.counts(), [1]);
    let [lo, hi] = [one.edges[0], one.edges[1]];
    assert!(
        (lo - 0.0025).abs() < 1e-12 && (hi - 0.0035).abs() < 1e-12,
        "{one:?}"
    );

    // Values whose spread is a hundred-millionth of their size, where
    // rounding puts the edges a hair inside them, are still all binned.
    let close = Histogram::new(
        vec![(0, 0.99999999), (1, 1.00000001)],
        1.0,
        [0.99999999, 1.00000001],
    );
    assert_eq!(close.counts().iter().sum::<usize>(), 2, "{close:?}");

    // A value that is not a number is in no bin.
    let gap = Histogram::new(vec![(0, 1.0), (1, f64::NAN), (2, 2.0)], 1.5, [0.5, 2.5]);
    assert_eq!(gap.counts().iter().sum::<usize>(), 2);
    assert!(Histogram::new(Vec::new(), 0.0, [0.0, 0.0]).edges.is_empty());
}

/// An outlier far past the rest sits alone in the last bin, and the bin
/// count stays within the cap.
#[test]
fn an_outlier_sits_alone_in_its_bin() {
    let mut values: Vec<(usize, f64)> = (0..16).map(|i| (i, 0.1 * (i as f64 - 8.0))).collect();
    values.push((16, 10.0));
    let plain: Vec<f64> = values.iter().map(|(_, v)| *v).collect();
    let s =
        sfmtool_core::reconstruction::image_adjustment_statistics::ComponentStatistics::of(&plain)
            .unwrap();
    let histogram = Histogram::of_component(values, &s, 1.0, false);
    let counts = histogram.counts();
    assert_eq!(counts.iter().sum::<usize>(), 17);
    let last = counts.iter().rposition(|&c| c > 0).unwrap();
    assert_eq!(histogram.bins[last], [(16, 10.0)], "{histogram:?}");
    assert!(counts.len() <= 3 * MAX_BINS, "{counts:?}");
    assert!(histogram.two_sd[1] < 10.0, "the outlier is past two sd");
}

/// A click on a bin selects its first image, and a click with one of its
/// images selected selects the next, wrapping round.
#[test]
fn a_click_steps_through_a_bins_images() {
    let histogram = Histogram::new(
        vec![(7, 0.12), (3, 0.11), (9, 0.13), (1, 1.0)],
        0.34,
        [0.0, 0.8],
    );
    let k = histogram.bins.iter().position(|b| b.len() == 3).unwrap();
    assert_eq!(histogram.next_in_bin(k, None), Some(3));
    assert_eq!(histogram.next_in_bin(k, Some(3)), Some(7));
    assert_eq!(histogram.next_in_bin(k, Some(7)), Some(9));
    assert_eq!(histogram.next_in_bin(k, Some(9)), Some(3));
    assert_eq!(histogram.next_in_bin(k, Some(42)), Some(3));
}

/// A camera with one image makes a one-bin histogram whose edges are half a
/// width either side of its value, which no count of decimals prints exactly:
/// they print with one decimal more than the width gives, and no more.
#[test]
fn a_one_bin_histogram_prints_one_decimal_past_its_width() {
    for (value, width) in [
        (1234.5678912, 200.0),
        (std::f64::consts::FRAC_1_SQRT_2, 0.1),
    ] {
        let edges = [value - width / 2.0, value + width / 2.0];
        assert_eq!(edge_decimals(&edges), decimals_for(width) + 1, "{edges:?}");
    }
    // A focal of 1234.5678912 in a bin 200 wide reads 1134.6 to 1334.6.
    let decimals = edge_decimals(&[1134.5678912, 1334.5678912]);
    assert_eq!(format!("{:.decimals$}", 1134.5678912), "1134.6");
}

// -- Over many values --------------------------------------------------------

/// A thousand values between 0 and 1, and with them one at -5 and one at 90.
fn with_far_values() -> Vec<(usize, f64)> {
    let mut values: Vec<(usize, f64)> = (0..1000).map(|i| (i, i as f64 / 1000.0)).collect();
    values.push((1000, -5.0));
    values.push((1001, 90.0));
    values
}

/// Over 400 values, the bins divide the range from the 1st to the 99th
/// percentile, and the values past either end are in one end bin each, whose
/// edges still bound every value it holds. Over the whole range the same
/// values would be nearly all in one bin.
#[test]
fn a_large_population_is_binned_between_its_percentiles() {
    let histogram = Histogram::new(with_far_values(), 0.5, [-8.0, 9.0]);
    assert_eq!(histogram.ends, [true, true]);
    let inner = histogram.inner_edges();
    assert!(
        inner[0] <= 0.01 && inner[0] > -0.05 && *inner.last().unwrap() >= 0.98,
        "{inner:?}"
    );
    assert!((inner[1] - inner[0] - 0.05).abs() < 1e-12, "{inner:?}");
    let counts = histogram.counts();
    assert_eq!(counts.iter().sum::<usize>(), 1002);
    assert_eq!(histogram.bins[0], [(1000, -5.0)]);
    assert_eq!(histogram.bins.last().unwrap()[..], [(1001, 90.0)]);
    assert!(counts.iter().all(|&count| count <= 60), "{counts:?}");
    for (bin, edge) in histogram.bins.iter().zip(histogram.edges.windows(2)) {
        for (_, value) in bin {
            assert!(
                edge[0] - 1e-9 <= *value && *value < edge[1] + 1e-9,
                "{value} in {edge:?}"
            );
        }
    }
    // An end bin runs to the step past its farthest value.
    let outer = [histogram.edges[0], *histogram.edges.last().unwrap()];
    assert!(outer[0] <= -5.0 && outer[1] > 90.0 + 1e-6, "{outer:?}");
    // An end bin is drawn as wide as the others.
    let drawn = histogram.drawn_edges();
    assert_eq!(drawn.len(), histogram.edges.len());
    for pair in drawn.windows(2) {
        assert!((pair[1] - pair[0] - 0.05).abs() < 1e-9, "{drawn:?}");
    }
}

/// A value stands at its place on the axis, and one in an end bin in the
/// middle of that bin, however far past the axis it is.
#[test]
fn a_value_s_place_is_on_the_axis_or_in_the_middle_of_its_end_bin() {
    let histogram = Histogram::new(with_far_values(), 0.5, [0.0, 1.0]);
    let bins = histogram.bins.len();
    // Each bin is 10 wide on screen, from 1 to `right - 1`.
    let right = 10.0 * bins as f32 + 2.0;
    let place = |value| histogram.place_of(value, 0.0, right).unwrap();
    assert!((place(-5.0) - 6.0).abs() < 1e-3, "{}", place(-5.0));
    assert!(
        (place(90.0) - (right - 6.0)).abs() < 1e-3,
        "{}",
        place(90.0)
    );
    let first = histogram.inner_edges()[0];
    assert!((place(first) - 11.0).abs() < 1e-3, "{}", place(first));
    let inside = place(first + 0.125);
    assert!((inside - 36.0).abs() < 1e-3, "{inside}");
    let empty = Histogram::new(Vec::new(), 0.0, [f64::NAN; 2]);
    assert_eq!(empty.place_of(0.0, 0.0, 100.0), None);
}

/// Four hundred values are still binned over their whole range, an end with
/// nothing past it has no end bin, and a population whose two percentiles
/// agree falls back to its whole range.
#[test]
fn end_bins_are_only_where_values_lie_past_the_percentiles() {
    let mut values = with_far_values();
    values.drain(..602);
    assert_eq!(values.len(), WHOLE_RANGE_MAX_COUNT);
    assert_eq!(Histogram::new(values, 0.8, [0.0, 1.0]).ends, [false; 2]);

    let mut above = with_far_values();
    above.remove(1000);
    let histogram = Histogram::new(above, 0.5, [0.0, 1.0]);
    assert_eq!(histogram.ends, [false, true]);
    assert_eq!(histogram.counts().iter().sum::<usize>(), 1001);

    let mut same: Vec<(usize, f64)> = (0..1000).map(|i| (i, 2.0)).collect();
    same.push((1000, 3.0));
    let histogram = Histogram::new(same, 2.0, [1.9, 2.1]);
    assert_eq!(histogram.ends, [false; 2]);
    assert_eq!(histogram.counts().iter().sum::<usize>(), 1001);
}

// -- What is drawn -----------------------------------------------------------

/// Draw `histogram` for one frame with `highlight`, at `width`.
fn draw(histogram: &Histogram, highlight: Highlight) -> egui::FullOutput {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 200.0))),
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |ui| {
        let labels = Labels {
            component: "offset",
            unit: "stops",
            items: ["image", "images"],
            per: "",
            selects: true,
            value: &|v| format!("{v}"),
            name: &|i| format!("image {i}"),
        };
        let id = ui.scope_id();
        show_histogram(ui, id, histogram, &labels, highlight, WIDTH);
    });
    output.textures_delta.clear();
    output
}

/// The accessible names of a frame's widgets.
fn names(output: &egui::FullOutput) -> Vec<String> {
    let update = output.platform_output.accesskit_update.as_ref();
    update
        .expect("AccessKit is on")
        .nodes
        .iter()
        .filter_map(|(_, node)| node.label().map(str::to_string))
        .collect()
}

/// An end bin says which end it holds, in its name and with a mark under it,
/// and never as a range that reads like the others'.
#[test]
fn an_end_bin_is_labelled_as_one() {
    let histogram = Histogram::new(with_far_values(), 0.5, [0.0, 1.0]);
    let output = draw(&histogram, Highlight::default());
    let names = names(&output);
    assert!(
        names.contains(&"offset below 0 stops: 1 image".to_string()),
        "{names:?}"
    );
    assert!(
        names.contains(&"offset 1.00 stops or more: 1 image".to_string()),
        "{names:?}"
    );
    let painted = crate::test_support::output_texts(&output);
    for mark in ["<", ">"] {
        assert!(painted.contains(&mark.to_string()), "{painted:?}");
    }
    // Neither far value stretches the axis.
    let ticks: Vec<f64> = painted.iter().filter_map(|t| t.parse().ok()).collect();
    assert!(!ticks.is_empty(), "{painted:?}");
    assert!(
        ticks.iter().all(|tick| (0.0..=1.0).contains(tick)),
        "{painted:?}"
    );
}

/// The bin of the selected item is outlined and the bin of the item hovered in
/// another panel has a brighter bar over a band. Both marks span the plot
/// though each of the two bins holds one item of 82, whose bar is under a
/// pixel tall, and the bars keep the height of their counts.
#[test]
fn the_marks_of_a_bin_with_one_item_span_the_plot() {
    let mut values: Vec<(usize, f64)> = (0..80).map(|i| (i, 5.0 + 0.001 * i as f64)).collect();
    values.extend([(80, 0.0), (81, 10.0)]);
    let histogram = Histogram::new(values, 5.0, [4.0, 6.0]);
    let (selected, hovered) = (80, 81);
    let highlight = Highlight {
        selected: Some(selected),
        hovered: Some(hovered),
    };
    let output = draw(&histogram, highlight);
    let ctx = egui::Context::default();
    assert_eq!(
        crate::test_support::output_bin_marks(&output, &ctx, "offset "),
        crate::test_support::expected_bin_marks(&histogram, selected, hovered)
    );

    // The bars are the shortest filled rectangle of each bin.
    let height = |output: &egui::FullOutput, x: std::ops::Range<f32>| {
        crate::test_support::output_rects(output)
            .iter()
            .filter(|r| r.fill.a() > 0 && x.contains(&r.rect.center().x))
            .map(|r| r.rect.height())
            .fold(f32::INFINITY, f32::min)
    };
    let plain = draw(&histogram, Highlight::default());
    for x in [0.0..WIDTH / 3.0, 2.0 * WIDTH / 3.0..WIDTH] {
        let marked = height(&output, x.clone());
        assert!(marked < 1.0, "the bar of one item is {marked} tall");
        assert_eq!(marked, height(&plain, x));
    }
}
