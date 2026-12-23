// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The property sheet model: the rows a form of a settings value shows, built
//! from a schema and a value, with no widget toolkit in it.
//!
//! A [`Sheet`] is a view of one value. It is built again after every edit,
//! which [`apply_edit`] applies to the value rather than to the sheet, so the
//! value stays the one state and a renderer keeps no copy of it to go stale.

use serde_json::{Map, Value};

use crate::error::{ParamPath, ParamsError, ParamsErrorKind};
use crate::schema::{Constraints, Field, FieldType, Range, Schema, Variant};

mod condition;
mod defaults;
mod edit;
mod text;

#[cfg(test)]
mod tests;

pub use condition::ConditionError;
pub use edit::{apply_edit, Edit};
pub(crate) use edit::{checked, lookup, resolve, selected_variant};

/// A settings value shown as rows: a [`Group`] of the struct's fields, and
/// what is wrong with the value.
///
/// ```
/// use sfmtool_params::serde_json::json;
/// use sfmtool_params::{apply_edit, Edit, ParamPath, Params, Sheet};
///
/// #[derive(Debug, Clone, Copy, PartialEq, Default, Params)]
/// pub enum Sampler {
///     #[default]
///     Bilinear,
///     #[param(label = "Lanczos (3 lobes)")]
///     Lanczos3,
/// }
///
/// #[derive(Debug, Clone, PartialEq, Params)]
/// pub struct LocalizeOptions {
///     pub sampler: Sampler,
///     /// Side of the window.
///     #[param(range = 1..=2048, unit = "px")]
///     pub window: u32,
///     #[param(show_if = "sampler == lanczos3", range = 1..=8)]
///     pub lobes: u8,
///     #[param(advanced, label = "Max shift")]
///     pub max_shift_px: f64,
/// }
///
/// impl Default for LocalizeOptions {
///     fn default() -> Self {
///         Self { sampler: Sampler::Bilinear, window: 7, lobes: 3, max_shift_px: 2.0 }
///     }
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let schema = LocalizeOptions::schema();
/// schema.check_conditions()?;
/// schema.check_defaults()?;
/// let mut value = LocalizeOptions::default().to_value();
/// apply_edit(&schema, &mut value, &ParamPath::root().key("window"), Edit::Set(json!(9)))?;
/// assert_eq!(
///     Sheet::build(&schema, &value).to_text(),
///     "\
/// Sampler: bilinear
/// Window: 9 px [changed]
/// Lobes: 3 [hidden]
/// Advanced
///   Max shift: 2.0
/// "
/// );
/// let options = LocalizeOptions::from_value(&value)?;
/// assert_eq!(options.window, 9);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Sheet {
    /// The struct's rows.
    pub root: Group,
    /// What is wrong with the value that no row shows: a key the schema does
    /// not know, or a value that is not an object at all. A row's own fault
    /// is its [`Row::problem`]; [`Sheet::problems`] lists both.
    pub unplaced_problems: Vec<ParamsError>,
}

/// The rows of a struct, or of a tagged variant's variant, in declaration
/// order, with the fields marked `advanced` in a section of their own.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Group {
    /// The rows of the fields not marked `advanced`.
    pub rows: Vec<Row>,
    /// The rows of the fields marked `advanced`, which a renderer shows in a
    /// collapsed section after `rows`.
    pub advanced: Vec<Row>,
}

/// One field of the value, a list element, or the value of a set optional.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// Where the row's value is in the whole value; the path an edit of the
    /// row names.
    pub path: ParamPath,
    /// The name shown: the field's label, or `[i]` for list element `i`.
    pub label: String,
    /// The field's doc comment, for a tooltip; empty when it has none.
    pub doc: &'static str,
    /// The field type as the sheet shows it, with the rows inside a group, a
    /// list, a set optional or a variant.
    pub content: RowContent,
    /// The unit of a number.
    pub unit: Option<&'static str>,
    /// What a number measures.
    pub quantity: Option<&'static str>,
    /// The values a number may take.
    pub range: Option<Range>,
    /// Whether a float may be infinite or NaN.
    pub allow_non_finite: bool,
    /// Whether a number is shown on a logarithmic scale.
    pub log_scale: bool,
    /// The row's current value, as JSON.
    pub value: Value,
    /// The value [`Edit::Reset`] gives the row: the field's default, which a
    /// set optional's value shares with its optional. `None` for a list
    /// element and every row inside one, since an element has no default of
    /// its own; its list's row says whether the whole list is at its default.
    pub default: Option<Value>,
    /// Whether `value` equals `default`; `None` where `default` is.
    pub is_default: Option<bool>,
    /// Whether the field's `show_if` condition does not hold. A hidden row is
    /// still part of the value; whether to draw it is the renderer's choice.
    pub hidden: bool,
    /// What is wrong with the value here, if anything: a wrong type, a number
    /// outside the range, an unknown variant.
    pub problem: Option<ParamsError>,
}

/// What a row holds and how it is edited.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum RowContent {
    /// `true` or `false`.
    Bool,
    /// A whole number from `min` to `max`, the bounds of its Rust type.
    Integer {
        /// The smallest value the Rust type holds.
        min: i128,
        /// The largest value the Rust type holds.
        max: i128,
    },
    /// A floating-point number.
    Float,
    /// A string.
    String,
    /// One of a list of names.
    Enum {
        /// The names, in declaration order.
        choices: Vec<Choice>,
    },
    /// A nested settings struct.
    Group(Group),
    /// A value that can be unset.
    Optional {
        /// The value's own row, at the same path, when it is set.
        inner: Option<Box<Row>>,
    },
    /// A list of values of one field type.
    List {
        /// One row per element, at paths ending in the element's index.
        elements: Vec<Row>,
    },
    /// An enum whose variants carry their own fields.
    Variant {
        /// The variants, in declaration order.
        choices: Vec<Choice>,
        /// The index in `choices` of the value's variant; `None` when the
        /// value names none of them, which the row's problem says.
        selected: Option<usize>,
        /// The selected variant's fields.
        fields: Group,
    },
    /// An op of a family with its own params.
    OpChoice {
        /// The family's members, in order: each one's id, title and doc.
        choices: Vec<Choice>,
        /// The index in `choices` of the member the value names; `None` when
        /// it names none of them, which the row's problem says.
        selected: Option<usize>,
        /// The selected member's params, at paths under the row's own path
        /// followed by `params`.
        params: Group,
    },
}

/// One variant an enum or tagged variant row offers, or one member an op
/// choice row offers, its id as the name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    /// The variant's wire name, the value an edit sets.
    pub name: &'static str,
    /// The name shown.
    pub label: &'static str,
    /// The variant's doc comment, for a tooltip.
    pub doc: &'static str,
    /// What the alternative is best at, when it does poorly and what it
    /// costs, for a reader choosing; empty where the schema states none, as
    /// it can for a variant with no settings of its own.
    pub good_for: &'static str,
}

impl Choice {
    fn of(variant: &Variant) -> Self {
        Self {
            name: variant.name,
            label: variant.label,
            doc: variant.doc,
            good_for: variant.good_for,
        }
    }
}

impl Sheet {
    /// The sheet of `value`, a value of the settings struct `schema`
    /// describes, as [`Params::to_value`](crate::Params::to_value) gives it.
    /// A key the value lacks shows its field's default, as
    /// [`Params::from_value`](crate::Params::from_value) would take it. A
    /// value that does not fit the schema still gives a sheet, with each
    /// fault in a row's problem or in `unplaced_problems`.
    pub fn build(schema: &Schema, value: &Value) -> Self {
        let mut unplaced_problems = Vec::new();
        let root = ParamPath::root();
        if !value.is_object() {
            unplaced_problems.push(crate::field::wrong_type(&root, "an object", value));
        }
        let root = build_group(schema, value, &root, false, false, &mut unplaced_problems);
        Self {
            root,
            unplaced_problems,
        }
    }

    /// Every problem of the value, the rows' in row order and then the
    /// unplaced ones. Empty when every row's value fits its field, though
    /// [`Params::from_value`](crate::Params::from_value) stays the final
    /// check of a whole value.
    pub fn problems(&self) -> Vec<&ParamsError> {
        let mut out = Vec::new();
        collect_group(&self.root, &mut out);
        out.extend(&self.unplaced_problems);
        out
    }
}

fn collect_group<'a>(group: &'a Group, out: &mut Vec<&'a ParamsError>) {
    for row in group.rows.iter().chain(&group.advanced) {
        collect_row(row, out);
    }
}

fn collect_row<'a>(row: &'a Row, out: &mut Vec<&'a ParamsError>) {
    out.extend(&row.problem);
    match &row.content {
        RowContent::Group(group)
        | RowContent::Variant { fields: group, .. }
        | RowContent::OpChoice { params: group, .. } => collect_group(group, out),
        RowContent::Optional { inner: Some(inner) } => collect_row(inner, out),
        RowContent::List { elements } => elements.iter().for_each(|row| collect_row(row, out)),
        _ => {}
    }
}

/// What a row takes from its field, or for a list element or a set
/// optional's value from the field that holds it.
#[derive(Clone)]
struct RowMeta {
    label: String,
    doc: &'static str,
    unit: Option<&'static str>,
    quantity: Option<&'static str>,
    constraints: Constraints,
    log_scale: bool,
}

impl RowMeta {
    fn of(field: &Field) -> Self {
        Self {
            label: field.label.to_owned(),
            doc: field.doc,
            unit: field.unit,
            quantity: field.quantity,
            constraints: field.constraints(),
            log_scale: field.log_scale,
        }
    }
}

/// The rows of `schema`'s fields in `value`, an object: a struct's, or with
/// `variant` a tagged variant's, whose `kind` key is not a field. With
/// `in_element`, the group is inside a list element, so its rows have no
/// default.
fn build_group(
    schema: &Schema,
    value: &Value,
    path: &ParamPath,
    variant: bool,
    in_element: bool,
    unplaced: &mut Vec<ParamsError>,
) -> Group {
    let empty = Map::new();
    let object = value.as_object().unwrap_or(&empty);
    for key in object.keys() {
        if !(variant && key == "kind") && schema.field(key).is_none() {
            let known = variant
                .then_some("kind")
                .into_iter()
                .chain(schema.fields.iter().map(|f| f.name))
                .collect();
            unplaced.push(ParamsError::new(
                path.key(key),
                ParamsErrorKind::UnknownKey { known },
            ));
        }
    }
    let mut group = Group::default();
    for field in &schema.fields {
        let value = object.get(field.name).unwrap_or(&field.default);
        let mut row = build_row(
            RowMeta::of(field),
            &field.field_type,
            value,
            (!in_element).then_some(&field.default),
            path.key(field.name),
            unplaced,
        );
        row.hidden = field
            .show_if
            .is_some_and(|show_if| !condition::holds(schema, object, show_if));
        if field.advanced {
            group.advanced.push(row);
        } else {
            group.rows.push(row);
        }
    }
    group
}

fn build_row(
    meta: RowMeta,
    field_type: &FieldType,
    value: &Value,
    default: Option<&Value>,
    path: ParamPath,
    unplaced: &mut Vec<ParamsError>,
) -> Row {
    let mut problem = None;
    let in_element = default.is_none();
    // A row with no rows inside it is checked whole, as an edit of it is.
    let check = || edit::checked(field_type, &meta.constraints, value, None, &path).err();
    let content = match field_type {
        FieldType::Bool => {
            problem = check();
            RowContent::Bool
        }
        FieldType::Integer { min, max } => {
            problem = check();
            RowContent::Integer {
                min: *min,
                max: *max,
            }
        }
        FieldType::Float { .. } => {
            problem = check();
            RowContent::Float
        }
        FieldType::String => {
            problem = check();
            RowContent::String
        }
        FieldType::Enum { variants } => {
            problem = check();
            RowContent::Enum {
                choices: variants.iter().map(Choice::of).collect(),
            }
        }
        FieldType::Struct(schema) => {
            if !value.is_object() {
                problem = Some(crate::field::wrong_type(&path, "an object", value));
            }
            RowContent::Group(build_group(
                schema, value, &path, false, in_element, unplaced,
            ))
        }
        FieldType::Optional(item) => RowContent::Optional {
            // The value's row is at the optional's path, so `Reset` there
            // gives it the optional's default.
            inner: (!value.is_null()).then(|| {
                Box::new(build_row(
                    meta.clone(),
                    item,
                    value,
                    default,
                    path.clone(),
                    unplaced,
                ))
            }),
        },
        FieldType::List(item) => {
            let elements = match value.as_array() {
                Some(elements) => elements
                    .iter()
                    .enumerate()
                    .map(|(i, element)| {
                        let meta = RowMeta {
                            label: format!("[{i}]"),
                            ..meta.clone()
                        };
                        build_row(meta, item, element, None, path.index(i), unplaced)
                    })
                    .collect(),
                None => {
                    problem = Some(crate::field::wrong_type(&path, "a list", value));
                    Vec::new()
                }
            };
            RowContent::List { elements }
        }
        FieldType::TaggedVariant { variants } => {
            let choices: Vec<Choice> = variants.iter().map(Choice::of).collect();
            let selected = match edit::selected_variant(variants, value, &path) {
                Ok(i) => Some(i),
                Err(error) => {
                    problem = Some(error);
                    None
                }
            };
            let fields = match selected {
                Some(i) => build_group(
                    &variants[i].fields,
                    value,
                    &path,
                    true,
                    in_element,
                    unplaced,
                ),
                None => Group::default(),
            };
            RowContent::Variant {
                choices,
                selected,
                fields,
            }
        }
        FieldType::OpChoice(choice) => {
            let choices: Vec<Choice> = choice
                .members
                .iter()
                .map(|member| Choice {
                    name: member.id,
                    label: member.label,
                    doc: member.doc,
                    good_for: member.good_for,
                })
                .collect();
            let selected = match edit::selected_member(choice, value, &path) {
                Ok(i) => Some(i),
                Err(error) => {
                    problem = Some(error);
                    None
                }
            };
            if let Some(map) = value.as_object() {
                for key in map.keys().filter(|key| *key != "op" && *key != "params") {
                    unplaced.push(ParamsError::new(
                        path.key(key),
                        ParamsErrorKind::UnknownKey {
                            known: vec!["op", "params"],
                        },
                    ));
                }
            }
            let params = match selected {
                Some(i) => {
                    let member = &choice.members[i];
                    let defaults = member.params.default_value();
                    let params = value.get("params").unwrap_or(&defaults);
                    if !params.is_object() {
                        problem = Some(crate::field::wrong_type(
                            &path.key("params"),
                            "an object",
                            params,
                        ));
                    }
                    build_group(
                        &member.params,
                        params,
                        &path.key("params"),
                        false,
                        in_element,
                        unplaced,
                    )
                }
                None => Group::default(),
            };
            RowContent::OpChoice {
                choices,
                selected,
                params,
            }
        }
    };
    Row {
        path,
        label: meta.label,
        doc: meta.doc,
        content,
        unit: meta.unit,
        quantity: meta.quantity,
        range: meta.constraints.range,
        allow_non_finite: meta.constraints.allow_non_finite,
        log_scale: meta.log_scale,
        is_default: default.map(|default| value == default),
        value: value.clone(),
        default: default.cloned(),
        hidden: false,
        problem,
    }
}
