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
use crate::per_element::as_list;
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
    /// Whether the value holds this setting, for a row of an op choice's
    /// params or of a group of them, which hold only the settings they are
    /// given: an op can act differently where a setting is given at its
    /// default than where it is left out. `None` for every other row, whose
    /// key the value always has.
    pub given: Option<bool>,
    /// Whether the field's `show_if` condition does not hold. A hidden row is
    /// still part of the value; whether to draw it is the renderer's choice.
    pub hidden: bool,
    /// What is wrong with the value here, if anything: a wrong type, a number
    /// outside the range, an unknown variant.
    pub problem: Option<ParamsError>,
}

impl Row {
    /// Whether the row is marked as changed, so that [`Edit::Reset`] has
    /// something to do: it is given, where rows are given
    /// ([`Self::given`]), and elsewhere its value differs from its default. A
    /// list element never is, since it has no default.
    pub fn is_changed(&self) -> bool {
        self.given.unwrap_or(self.is_default == Some(false))
    }

    /// Marks the row as given or not, and with it the row of a set optional's
    /// value, which is the same setting.
    fn set_given(&mut self, given: bool) {
        self.given = Some(given);
        if let RowContent::Optional { inner: Some(inner) } = &mut self.content {
            inner.set_given(given);
        }
    }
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
        let root = build_group(
            schema,
            value,
            None,
            &root,
            false,
            Within::Value,
            &mut unplaced_problems,
        );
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

/// Where a group's rows are, which says what they are compared with.
#[derive(Clone, Copy, PartialEq)]
enum Within {
    /// A value that holds every key of its groups.
    Value,
    /// An op choice's params, or a group of them, which hold only the keys
    /// they were given.
    Given,
    /// A group of an op choice's params that the value does not hold, shown at
    /// its default: no row in it is given.
    NotGiven,
    /// A list element, whose rows have no default.
    Element,
}

impl Within {
    /// Where the rows inside a value that is written whole are: an optional
    /// value or a tagged variant.
    fn whole(self) -> Self {
        match self {
            Within::Given | Within::NotGiven => Within::Value,
            other => other,
        }
    }
}

/// The rows of `schema`'s fields in `value`, an object: a struct's, or with
/// `variant` a tagged variant's, whose `kind` key is not a field. A row's
/// default is the one `default`, the group's own, holds, and its field's where
/// it holds none: a tagged variant that is a field's default can hold other
/// values than the variant's fields default to.
fn build_group(
    schema: &Schema,
    value: &Value,
    default: Option<&Value>,
    path: &ParamPath,
    variant: bool,
    within: Within,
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
        let held = object.get(field.name);
        let value = held.unwrap_or(&field.default);
        let mut row = build_row(
            RowMeta::of(field),
            &field.field_type,
            value,
            (within != Within::Element).then(|| {
                default
                    .and_then(|default| default.get(field.name))
                    .unwrap_or(&field.default)
            }),
            path.key(field.name),
            match within {
                Within::Given if held.is_none() => Within::NotGiven,
                _ => within,
            },
            unplaced,
        );
        match within {
            Within::Given => {
                let empty = matches!(field.field_type, FieldType::Struct(_))
                    && value.as_object().is_some_and(Map::is_empty);
                row.set_given(held.is_some() && !empty);
            }
            Within::NotGiven => row.set_given(false),
            Within::Value | Within::Element => {}
        }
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
    within: Within,
    unplaced: &mut Vec<ParamsError>,
) -> Row {
    let mut problem = None;
    // A row with no rows inside it is checked whole, as an edit of it is.
    let check = || edit::checked(field_type, &meta.constraints, value, None, false, &path).err();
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
                schema, value, default, &path, false, within, unplaced,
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
                    within.whole(),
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
                        let path = path.index(i);
                        build_row(meta, item, element, None, path, Within::Element, unplaced)
                    })
                    .collect(),
                None => {
                    problem = Some(crate::field::wrong_type(&path, "a list", value));
                    Vec::new()
                }
            };
            RowContent::List { elements }
        }
        FieldType::PerElement { element, item } => {
            let list = as_list(*element, item);
            return build_row(meta, &list, value, default, path, within, unplaced);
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
                    default.filter(|default| default.get("kind") == value.get("kind")),
                    &path,
                    true,
                    within.whole(),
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
                        default
                            .filter(|default| default.get("op") == value.get("op"))
                            .and_then(|default| default.get("params")),
                        &path.key("params"),
                        false,
                        match within {
                            Within::Element => within,
                            _ => Within::Given,
                        },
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
        given: None,
        hidden: false,
        problem,
    }
}
