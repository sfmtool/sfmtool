// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The settings schemas of the five normal steps (`#[derive(Params)]`,
//! `specs/params.md`): each default fits its own fields and comes back from
//! JSON unchanged, each range agrees with the step's own `check`, and the
//! wire names are the names the Python binding takes today.

use std::collections::BTreeSet;

use sfmtool_params::serde_json::{json, Map, Value};
use sfmtool_params::{
    FieldType, FloatWidth, Limit, ParamField, ParamPath, Params, Schema, ValueField,
};

use crate::bench::normal::{
    FiniteDifferenceOptions, GridPlaneNormalOptions, GrownPlaneNormalOptions,
    MaskedPlaneNormalOptions, NormalError, PairwiseFlowNormalOptions, PieceLayout,
};
use crate::camera::sampler::{Sampler, SamplerChoice};

/// The schema's defaults fit their fields, its conditions name fields that
/// exist, and the default comes back from its own JSON unchanged.
fn assert_schema_round_trips<T: Params + PartialEq + std::fmt::Debug>(name: &str) {
    let schema = T::schema();
    schema
        .check_defaults()
        .unwrap_or_else(|e| panic!("{name}: a default breaks its field: {e}"));
    schema
        .check_conditions()
        .unwrap_or_else(|e| panic!("{name}: a condition is malformed: {e:?}"));
    let default = T::default();
    let value = default.to_value();
    assert_eq!(value, schema.default_value(), "{name}: schema defaults");
    let back = T::from_value(&value).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(back, default, "{name}: round trip through JSON");
}

#[test]
fn every_normal_step_schema_round_trips_its_default() {
    assert_schema_round_trips::<FiniteDifferenceOptions>("FiniteDifferenceOptions");
    assert_schema_round_trips::<GridPlaneNormalOptions>("GridPlaneNormalOptions");
    assert_schema_round_trips::<GrownPlaneNormalOptions>("GrownPlaneNormalOptions");
    assert_schema_round_trips::<MaskedPlaneNormalOptions>("MaskedPlaneNormalOptions");
    assert_schema_round_trips::<PairwiseFlowNormalOptions>("PairwiseFlowNormalOptions");
}

/// The values at and just outside `range`'s limits for a number of field
/// type `item`, in the precision the field holds, each with whether it is
/// outside: an inclusive start and one below it, an inclusive end and one
/// above it, and an exclusive end with the one below it.
fn limit_values(item: &FieldType, range: &sfmtool_params::Range) -> Vec<(Value, bool)> {
    let mut out = Vec::new();
    match item {
        FieldType::Integer { min, max } => {
            let int = |limit: &Limit| match *limit {
                Limit::Integer(i) => i,
                Limit::Float(x) => panic!("a float limit {x} on an integer field"),
            };
            if let Some(start) = range.start.as_ref().map(int) {
                out.push((json!(start), false));
                if start > *min {
                    out.push((json!(start - 1), true));
                }
            }
            if let Some(end) = range.end.as_ref().map(int) {
                let (inside, outside) = if range.end_inclusive {
                    (end, end + 1)
                } else {
                    (end - 1, end)
                };
                out.push((json!(inside), false));
                if outside <= *max {
                    out.push((json!(outside), true));
                }
            }
        }
        FieldType::Float { width } => {
            let float = |limit: &Limit| match *limit {
                Limit::Integer(i) => i as f64,
                Limit::Float(x) => x,
            };
            let below = |x: f64| match width {
                FloatWidth::F32 => f64::from((x as f32).next_down()),
                _ => x.next_down(),
            };
            let above = |x: f64| match width {
                FloatWidth::F32 => f64::from((x as f32).next_up()),
                _ => x.next_up(),
            };
            if let Some(start) = range.start.as_ref().map(float) {
                out.push((json!(start), false));
                out.push((json!(below(start)), true));
            }
            if let Some(end) = range.end.as_ref().map(float) {
                if range.end_inclusive {
                    out.push((json!(end), false));
                    out.push((json!(above(end)), true));
                } else {
                    out.push((json!(below(end)), false));
                    out.push((json!(end), true));
                }
            }
        }
        other => panic!("a range on a field of type {other:?}"),
    }
    out
}

/// One value at or just outside a limit of a ranged field.
struct LimitCase {
    /// The field's path from the root.
    path: Vec<&'static str>,
    /// The whole field's value: a list keeps its default elements with the
    /// first replaced, and an optional value holds the number.
    value: Value,
    /// Whether the value is outside the range.
    outside: bool,
}

/// The limit cases of every field with a range in `schema`, at every depth.
fn limit_cases(schema: &Schema, prefix: &[&'static str]) -> Vec<LimitCase> {
    let mut out = Vec::new();
    for field in &schema.fields {
        let mut path = prefix.to_vec();
        path.push(field.name);
        if let FieldType::Struct(nested) = &field.field_type {
            out.extend(limit_cases(nested, &path));
            continue;
        }
        let Some(range) = &field.range else {
            continue;
        };
        let (item, in_list) = match &field.field_type {
            FieldType::Optional(item) => (item.as_ref(), false),
            FieldType::List(item) => (item.as_ref(), true),
            item => (item, false),
        };
        for (number, outside) in limit_values(item, range) {
            let value = if in_list {
                let mut list = field.default.as_array().expect("a list default").clone();
                assert!(!list.is_empty(), "{path:?}: an empty default list");
                list[0] = number;
                Value::Array(list)
            } else {
                number
            };
            out.push(LimitCase {
                path: path.clone(),
                value,
                outside,
            });
        }
    }
    out
}

/// `{ "a": { "b": value } }` for the path `["a", "b"]`.
fn nested(path: &[&str], value: Value) -> Value {
    path.iter().rev().fold(value, |inner, key| {
        let mut object = Map::new();
        object.insert((*key).to_owned(), inner);
        Value::Object(object)
    })
}

/// The step's own `check` and `Params::check` judge `T`'s default and the
/// limits of every range in its schema alike: both take the default and a
/// value at each limit, and both refuse a value just outside one.
///
/// `refused_at_limit` lists, as dotted paths, the fields whose limit the
/// step refuses while the schema takes it, because a range cannot say what
/// the step's check does: a bound the value must be above rather than at
/// least, or a rule across two fields that the limit breaks at the other
/// field's default. The test asserts that the step refuses each at one of
/// its limits at least, so the list is exactly those fields.
fn assert_ranges_agree<T>(
    name: &str,
    step_check: impl Fn(&T) -> Result<(), NormalError>,
    refused_at_limit: &[&str],
) where
    T: Params + std::fmt::Debug,
{
    let default = T::default();
    step_check(&default).unwrap_or_else(|e| panic!("{name}: the step refuses its default: {e}"));
    Params::check(&default)
        .unwrap_or_else(|e| panic!("{name}: the schema refuses its default: {e}"));
    let cases = limit_cases(&T::schema(), &[]);
    assert!(!cases.is_empty(), "{name}: no ranged field");
    let mut refused = BTreeSet::new();
    for LimitCase {
        path,
        value,
        outside,
    } in cases
    {
        let mut options = T::default();
        // Sets the value without checking it, as a Rust caller can.
        options
            .update_from_field_value(&nested(&path, value.clone()), &ParamPath::root())
            .unwrap_or_else(|e| panic!("{name}: {path:?} = {value}: {e}"));
        let schema_takes = Params::check(&options).is_ok();
        let step_takes = step_check(&options).is_ok();
        let dotted = path.join(".");
        if outside {
            assert!(!schema_takes, "{name}: the schema takes {dotted} = {value}");
            assert!(!step_takes, "{name}: the step takes {dotted} = {value}");
        } else {
            assert!(
                schema_takes,
                "{name}: the schema refuses {dotted} = {value}"
            );
            if !step_takes {
                assert!(
                    refused_at_limit.contains(&dotted.as_str()),
                    "{name}: the step refuses {dotted} = {value}, inside the range"
                );
                refused.insert(dotted);
            }
        }
    }
    let listed: BTreeSet<String> = refused_at_limit.iter().map(|s| s.to_string()).collect();
    assert_eq!(refused, listed, "{name}: the limits the step refuses");
}

/// The Grown Plane fields whose limit the step refuses: each `range = 0.0..`
/// whose check is "above 0", `rung_ratio` at 1, which must be above it,
/// `stage_turn_cap_deg` at 0, and `first_rung_max_deg` at 0, under the
/// default `first_rung_min_deg`.
const GROWN_PLANE_REFUSED_AT_LIMIT: [&str; 7] = [
    "window_fractions",
    "zncc_tolerance",
    "target_sigma_deg",
    "first_rung_max_deg",
    "rung_ratio",
    "stage_turn_cap_deg",
    "min_stage_turn_cap_deg",
];

#[test]
fn each_range_agrees_with_the_steps_own_check() {
    assert_ranges_agree::<FiniteDifferenceOptions>("FiniteDifferenceOptions", |o| o.check(), &[]);
    assert_ranges_agree::<GridPlaneNormalOptions>("GridPlaneNormalOptions", |o| o.check(), &[]);
    assert_ranges_agree::<GrownPlaneNormalOptions>(
        "GrownPlaneNormalOptions",
        |o| o.check(),
        &GROWN_PLANE_REFUSED_AT_LIMIT,
    );
    let mut masked: Vec<String> = GROWN_PLANE_REFUSED_AT_LIMIT
        .iter()
        .map(|path| format!("grown_plane.{path}"))
        .collect();
    masked.extend(
        [
            // Above 0.
            "max_view_angle_deg",
            "max_chi2",
            "max_height_sigma",
            "huber",
            "damping",
            "max_step_deg",
            "converged_deg",
            // At 64, under `min_read_samples`' default 48, which must be two
            // cells.
            "cell_side",
        ]
        .map(String::from),
    );
    let masked: Vec<&str> = masked.iter().map(String::as_str).collect();
    assert_ranges_agree::<MaskedPlaneNormalOptions>(
        "MaskedPlaneNormalOptions",
        |o| o.check(),
        &masked,
    );
    // Every one above 0.
    assert_ranges_agree::<PairwiseFlowNormalOptions>(
        "PairwiseFlowNormalOptions",
        |o| o.check(),
        &[
            "max_view_angle_deg",
            "max_normal_from_mean_view_deg",
            "fallback_radius",
            "radii",
            "grid_tilt_step_deg",
            "grid_azimuth_step_deg",
            "tukey_c",
            "correlation_length_px",
            "noise_false_alarm",
            "max_sigma_deg",
            "max_mean_chi2",
            "single_pair_radius",
        ],
    );
}

/// A setting the step takes as infinite, whose doc says what infinity
/// means there, is taken as infinite by the schema too.
#[test]
fn an_infinite_setting_the_step_takes_is_one_the_schema_takes() {
    for key in ["weak_turn_deg", "stage_turn_cap_deg"] {
        let options = GrownPlaneNormalOptions::from_value(&json!({ key: "inf" }))
            .unwrap_or_else(|e| panic!("{key}: {e}"));
        options.check().unwrap_or_else(|e| panic!("{key}: {e}"));
    }
    for key in ["max_sigma_deg", "max_mean_chi2"] {
        let options = PairwiseFlowNormalOptions::from_value(&json!({ key: "inf" }))
            .unwrap_or_else(|e| panic!("{key}: {e}"));
        options.check().unwrap_or_else(|e| panic!("{key}: {e}"));
    }
}

/// Every path in `schema` that holds a value rather than a group, dotted.
fn leaf_paths(schema: &Schema, prefix: &str, out: &mut BTreeSet<String>) {
    for field in &schema.fields {
        let path = if prefix.is_empty() {
            field.name.to_owned()
        } else {
            format!("{prefix}.{}", field.name)
        };
        match &field.field_type {
            FieldType::Struct(nested) => leaf_paths(nested, &path, out),
            _ => {
                out.insert(path);
            }
        }
    }
}

/// The schema path a keyword of the Python binding sets. The binding takes
/// most settings by their own name, `flow_` plus the name for the flow's,
/// and the reading the step ends with by four keywords of `fit`; `resolution`
/// sets `fit.refine.resolution` with the two localizers' (`FitOptions::at_resolution`).
fn python_keyword_path(keyword: &str) -> String {
    match keyword {
        "max_seed_offset_px" | "max_cache_bytes" => format!("fit.evaluate.{keyword}"),
        "sigma_px" | "depth_likelihood_ratio_threshold" => format!("fit.{keyword}"),
        "resolution" => "fit.refine.resolution".to_owned(),
        _ => match keyword.strip_prefix("flow_") {
            // `flow_floor_px` is the step's own, not the flow's.
            Some(name) if keyword != "flow_floor_px" => format!("flow.{name}"),
            _ => keyword.to_owned(),
        },
    }
}

/// The settings keywords of `sfmtool._sfmtool.bench`'s normal steps, from
/// their `#[pyo3(signature = …)]`s in `crates/sfmtool-py/src/bench/`
/// (`normal.rs`, `pairwise_flow_normal.rs` and `masked_plane_normal.rs`),
/// without the arguments that are not settings (`track`, `edited`, `images`,
/// `progress`). A Rust test cannot read a pyo3 signature, so the lists are
/// written here.
const FIT_KEYWORDS: [&str; 4] = [
    "max_seed_offset_px",
    "max_cache_bytes",
    "sigma_px",
    "depth_likelihood_ratio_threshold",
];
const FINITE_DIFFERENCE_KEYWORDS: [&str; 3] = ["layout", "pieces", "overlap_fraction"];
const GRID_PLANE_KEYWORDS: [&str; 9] = [
    "working_resolution",
    "cell_shift_bound_px",
    "min_cell_zncc",
    "min_cell_curvature",
    "update_tolerance_px",
    "max_iterations",
    "acceptance",
    "max_normal_precision_deg",
    "record_detail",
];
const GROWN_PLANE_KEYWORDS: [&str; 25] = [
    "resolution",
    "working_resolution",
    "spot_window",
    "window_fractions",
    "zncc_tolerance",
    "max_agreement_distance",
    "min_held_zncc",
    "low_confidence_sigma_deg",
    "weak_turn_deg",
    "min_turn_sigma_ratio",
    "max_pairs",
    "target_sigma_deg",
    "max_selected_views",
    "first_rung_deg",
    "first_rung_min_deg",
    "first_rung_max_deg",
    "rung_ratio",
    "min_coverage",
    "max_iterations",
    "initial_damping",
    "min_improvement",
    "turned_support",
    "stage_turn_cap_deg",
    "min_stage_turn_cap_deg",
    "max_grid_rounds",
];
const PAIRWISE_FLOW_KEYWORDS: [&str; 35] = [
    "rounds",
    "max_view_angle_deg",
    "max_normal_from_mean_view_deg",
    "fallback_radius",
    "min_samples_per_patch",
    "max_samples_per_patch",
    "crop_half_extents",
    "min_crop_half_width_px",
    "max_crop_samples",
    "radii",
    "max_pairs",
    "max_grid_tilt_deg",
    "grid_tilt_step_deg",
    "grid_azimuth_step_deg",
    "tukey_c",
    "correlation_length_px",
    "noise_false_alarm",
    "flow_floor_px",
    "max_sigma_deg",
    "agreement_sigmas",
    "agreement_margin_deg",
    "max_mean_chi2",
    "single_pair_radius",
    "flow_patch_size",
    "flow_patch_stride",
    "flow_grad_descent_iterations",
    "flow_finest_scale",
    "flow_coarsest_scale",
    "flow_variational_refinement",
    "flow_variational_jacobi_iterations",
    "flow_variational_outer_iterations_base",
    "flow_variational_alpha",
    "flow_variational_gamma",
    "flow_variational_delta",
    "flow_normalize_patches",
];
const MASKED_PLANE_KEYWORDS: [&str; 27] = [
    "start",
    "colour_reading",
    "max_views",
    "max_view_angle_deg",
    "read_half_extents",
    "min_read_samples",
    "max_read_samples",
    "cell_side",
    "cell_reach",
    "min_view_zncc",
    "shift_floor_samples",
    "min_cell_coverage",
    "height_sigmas",
    "max_chi2",
    "max_height_sigma",
    "off_parallax_px",
    "hysteresis_sigmas",
    "overlap",
    "huber",
    "fit_iterations",
    "max_rounds",
    "damping",
    "max_step_deg",
    "converged_deg",
    "reversal_sigmas",
    "read_back_drop",
    "max_step_halvings",
];

/// Each keyword of the binding names a path of `T`'s schema, and each
/// setting directly on `T` that is not a group is a keyword of the binding:
/// a renamed field, or a keyword the schema spells differently, fails.
/// `groups_not_taken` lists the groups whose settings the binding does not
/// take, and `fields_not_taken` the settings outside a group it does not.
fn assert_python_names<T: Params>(
    name: &str,
    keywords: &[&str],
    groups_not_taken: &[&str],
    fields_not_taken: &[&str],
) {
    let schema = T::schema();
    let mut paths = BTreeSet::new();
    leaf_paths(&schema, "", &mut paths);
    for keyword in keywords.iter().chain(&FIT_KEYWORDS) {
        let path = python_keyword_path(keyword);
        assert!(
            paths.contains(&path),
            "{name}: the binding's keyword {keyword} sets {path}, which the schema lacks"
        );
    }
    let taken: BTreeSet<String> = keywords
        .iter()
        .chain(&FIT_KEYWORDS)
        .map(|k| python_keyword_path(k))
        .collect();
    for path in &paths {
        let group = path.split('.').next().expect("a path");
        if path.contains('.') && groups_not_taken.contains(&group) {
            continue;
        }
        // The binding takes only `fit`'s four keywords and `resolution`.
        if group == "fit" {
            continue;
        }
        if fields_not_taken.contains(&path.as_str()) {
            assert!(!taken.contains(path), "{name}: {path} is taken after all");
            continue;
        }
        assert!(
            taken.contains(path),
            "{name}: no keyword of the binding sets {path}"
        );
    }
}

#[test]
fn the_wire_names_are_the_python_bindings_keywords() {
    assert_python_names::<FiniteDifferenceOptions>(
        "FiniteDifferenceOptions",
        &FINITE_DIFFERENCE_KEYWORDS,
        &[],
        &[],
    );
    assert_python_names::<GridPlaneNormalOptions>(
        "GridPlaneNormalOptions",
        &GRID_PLANE_KEYWORDS,
        &["plane"],
        &[],
    );
    assert_python_names::<GrownPlaneNormalOptions>(
        "GrownPlaneNormalOptions",
        &GROWN_PLANE_KEYWORDS,
        &[],
        &[],
    );
    // `refine_normals` takes the grown-plane keywords for the Grown Plane
    // stage; `masked_plane_normal` runs that stage at its defaults.
    assert_python_names::<MaskedPlaneNormalOptions>(
        "MaskedPlaneNormalOptions",
        &MASKED_PLANE_KEYWORDS,
        &["grown_plane"],
        &[],
    );
    let mut pairwise = PAIRWISE_FLOW_KEYWORDS.to_vec();
    pairwise.push("resolution");
    assert_python_names::<PairwiseFlowNormalOptions>(
        "PairwiseFlowNormalOptions",
        &pairwise,
        &[],
        &["flow.gpu_min_pixels"],
    );
    // `masked_plane_normal`'s `warm_start` is per-track state, not a setting.
    assert!(MaskedPlaneNormalOptions::schema()
        .field("warm_start")
        .is_none());
}

/// The variant names of the field at `path` of `schema`, an enum or a
/// tagged variant.
fn variant_names(schema: &Schema, path: &[&str]) -> Vec<&'static str> {
    let (last, groups) = path.split_last().expect("a path");
    let mut schema = schema;
    for group in groups {
        match &schema.field(group).expect("a group").field_type {
            FieldType::Struct(nested) => schema = nested,
            other => panic!("{group} is {other:?}"),
        }
    }
    match &schema.field(last).expect("a field").field_type {
        FieldType::Enum { variants } | FieldType::TaggedVariant { variants } => {
            variants.iter().map(|v| v.name).collect()
        }
        other => panic!("{last} is {other:?}"),
    }
}

#[test]
fn the_variant_names_are_the_words_the_bindings_take() {
    // `parse_layout`, `parse_acceptance` and `parse_start` in the Python
    // binding, and `parse_patch_window` and `localize_keypoints`'
    // `search_strategy` for the localizer's.
    assert_eq!(
        variant_names(&FiniteDifferenceOptions::schema(), &["layout"]),
        ["cross", "grid"]
    );
    assert_eq!(
        variant_names(&GridPlaneNormalOptions::schema(), &["acceptance"]),
        ["windowed_zncc", "none"]
    );
    assert_eq!(
        variant_names(&MaskedPlaneNormalOptions::schema(), &["start"]),
        ["grown_plane", "given"]
    );
    let fit = FiniteDifferenceOptions::schema();
    assert_eq!(
        variant_names(&fit, &["fit", "localize", "window"]),
        ["uniform", "gaussian", "gaussian_disk"]
    );
    assert_eq!(
        variant_names(&fit, &["fit", "localize", "search_strategy"]),
        ["exhaustive", "plus_descent"]
    );
    // The sampler's names are `SamplerChoice::name`'s, which the bindings
    // and the command line take.
    assert_eq!(
        variant_names(&fit, &["fit", "refine", "sampler"]),
        ["per_view", "bilinear", "bilinear_mip", "anisotropic"]
    );
    for choice in [
        SamplerChoice::per_view(),
        Sampler::Bilinear.into(),
        Sampler::BilinearMip.into(),
        Sampler::Anisotropic.into(),
    ] {
        let value = choice.to_field_value();
        assert_eq!(value["kind"], choice.name(), "{choice:?}");
        let back = SamplerChoice::from_field_value(&value, &ParamPath::root()).expect("read");
        assert_eq!(back, choice);
    }
    let layout = PieceLayout::Grid.to_field_value();
    assert_eq!(layout, json!("grid"));
}
