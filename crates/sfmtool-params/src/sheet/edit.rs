// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Edits of a settings value at a path, each checked against the field there
//! before it changes anything.

use serde_json::{Map, Value};

use crate::error::{quoted_list, ParamPath, ParamsError, ParamsErrorKind, PathSegment};
use crate::field::{integer_of, wrong_type, ParamField, ValueField};
use crate::json::{integer_bounds, integer_value};
use crate::per_element::as_list;
use crate::schema::{
    Constraints, Field, FieldType, FloatWidth, OpChoiceType, Range, Schema, Variant,
};

/// One change a property sheet makes to a settings value, at a row's path.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    /// Set the field to a value, checked against the field: its type, its
    /// range, its finiteness, its variant names. A struct's object changes
    /// only the keys it names, as
    /// [`Params::from_value`](crate::Params::from_value) reads a partial
    /// object; a tagged variant's object takes its missing fields' defaults.
    Set(Value),
    /// Set the field, or a whole group, to its default. Refused inside a list
    /// element, which has no default of its own. An op choice's params hold
    /// only the settings they are given, so there a reset removes the
    /// setting's key, and each group the removal leaves empty.
    Reset,
    /// Switch a tagged variant to the variant of this wire name, its fields
    /// at their defaults. Choosing the variant the value already has changes
    /// nothing.
    SelectVariant(String),
    /// Switch an op choice to the member of this id, its params at the
    /// member's defaults. Choosing the member the value already names changes
    /// nothing.
    SelectOp(String),
    /// Set an optional value, when it was unset to its item type's
    /// [`default_value`](FieldType::default_value) brought into the field's
    /// range, or clear it to `null`.
    SetPresent(bool),
    /// Add an element at the end of a list, at its item type's
    /// [`default_value`](FieldType::default_value) brought into the field's
    /// range.
    AddElement,
    /// Remove the list element at this index.
    RemoveElement(usize),
}

/// Applies `edit` at `path` in `value`, a value of the struct `schema`
/// describes, as [`Sheet::build`](crate::Sheet::build) reads it. An edit that
/// does not fit the field is refused with an error that names the path, and
/// `value` is left as it was. The root path names the whole value.
///
/// A path into an optional value reaches through it when it is set, as the
/// JSON does: the path of `Option<Vec<f64>>` and of its list is the same, so
/// [`Edit::AddElement`] there adds to the list. After an edit, build the sheet
/// again from the value.
///
/// Under an op choice, a key the value does not have stands at its default, and
/// an edit adds that key and no other of its group: an edit inside an optional
/// value or a tagged variant adds that value whole, since each is read whole.
pub fn apply_edit(
    schema: &Schema,
    value: &mut Value,
    path: &ParamPath,
    edit: Edit,
) -> Result<(), ParamsError> {
    let root = FieldType::Struct(schema.clone());
    let target = resolve(&root, value, path)?;
    if matches!(edit, Edit::Reset) && target.given_only && !target.is_params {
        remove(value, path.segments());
        return Ok(());
    }
    let current = target.current.as_ref();
    let new = match edit {
        Edit::Set(new) => checked(
            &target.field_type,
            &target.constraints,
            &new,
            // A group of an op choice's params starts from the keys it was
            // given, not from its defaults.
            match target.given_only {
                true => lookup(value, path),
                false => current,
            },
            target.given_only,
            path,
        )?,
        Edit::Reset => target.default.ok_or_else(|| {
            cannot_edit(
                path,
                "a list element has no default; set it, or remove it from its list",
            )
        })?,
        Edit::SelectVariant(name) => {
            let FieldType::TaggedVariant { variants } = through_set_optional(&target, current)
            else {
                return Err(cannot_edit(path, "this field is not a tagged variant"));
            };
            let names: Vec<&'static str> = variants.iter().map(|v| v.name).collect();
            let Some(variant) = variants.iter().find(|v| v.name == name) else {
                return Err(ParamsError::new(
                    path.key("kind"),
                    ParamsErrorKind::UnknownVariant {
                        got: name,
                        valid: names,
                    },
                ));
            };
            let current_kind = current.and_then(|v| v.get("kind")).and_then(Value::as_str);
            match current {
                Some(current) if current_kind == Some(variant.name) => current.clone(),
                _ => variant.default_value(),
            }
        }
        Edit::SelectOp(id) => {
            let FieldType::OpChoice(choice) = through_set_optional(&target, current) else {
                return Err(cannot_edit(path, "this field is not an op choice"));
            };
            let Some(member) = choice.member(&id) else {
                return Err(ParamsError::new(
                    path.key("op"),
                    ParamsErrorKind::UnknownOp {
                        got: id,
                        valid: choice.ids(),
                    },
                ));
            };
            let current_op = current.and_then(|v| v.get("op")).and_then(Value::as_str);
            match current {
                Some(current) if current_op == Some(member.id) => current.clone(),
                _ => member.default_value(),
            }
        }
        Edit::SetPresent(present) => {
            let FieldType::Optional(item) = &target.field_type else {
                return Err(cannot_edit(path, "this field is not an optional value"));
            };
            match current {
                Some(current) if present && !current.is_null() => current.clone(),
                _ if present => new_value(item, &target.constraints, path)?,
                _ => Value::Null,
            }
        }
        Edit::AddElement | Edit::RemoveElement(_) => {
            let FieldType::List(item) = through_set_optional(&target, current) else {
                return Err(cannot_edit(path, "this field is not a list"));
            };
            let mut elements = current
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            match edit {
                Edit::RemoveElement(index) if index >= elements.len() => {
                    return Err(no_element(path, elements.len(), index));
                }
                Edit::RemoveElement(index) => {
                    elements.remove(index);
                }
                _ => elements.push(new_value(item, &target.constraints, path)?),
            }
            Value::Array(elements)
        }
    };
    // Every refusal returned above, so the value changes only here.
    *slot(value, path, &target.missing) = new;
    Ok(())
}

/// Removes the last key of `path` from `value`, and each object above it that
/// is left empty, down to the params of the op choice the path is in, which
/// stay, empty where the last of them goes.
fn remove(value: &mut Value, path: &[PathSegment]) {
    let Some((PathSegment::Key(key), rest)) = path.split_first() else {
        return;
    };
    let Some(map) = value.as_object_mut() else {
        return;
    };
    if let Some(inner) = map.get_mut(key) {
        remove(inner, rest);
        let emptied =
            !rest.is_empty() && key != "params" && inner.as_object().is_some_and(Map::is_empty);
        if rest.is_empty() || emptied {
            map.remove(key);
        }
    }
}

/// The field at a path: its field type, the checks its attributes add, and
/// the value [`Edit::Reset`] gives it.
pub(crate) struct Target {
    pub(crate) field_type: FieldType,
    constraints: Constraints,
    /// `None` inside a list element, which has no default of its own.
    default: Option<Value>,
    /// The value at the path, or what a missing key stands for.
    current: Option<Value>,
    /// Whether the field is one of an op choice's params, or in a group of
    /// them, where the value holds only the keys it was given. A field inside
    /// an optional value, a tagged variant or a list there is not, since those
    /// are written whole.
    given_only: bool,
    /// Whether the field is an op choice's params as a whole, whose reset
    /// gives the default's params rather than removing a key.
    is_params: bool,
    /// Per step of the path, what an edit puts at that step where the value
    /// has nothing there.
    missing: Vec<Value>,
}

fn cannot_edit(path: &ParamPath, reason: &str) -> ParamsError {
    ParamsError::new(
        path.clone(),
        ParamsErrorKind::CannotEdit {
            reason: reason.to_owned(),
        },
    )
}

/// The value a new list element or a newly set optional value starts at:
/// the item type's [`default_value`](FieldType::default_value), a number
/// brought into the field's range, and checked as [`Edit::Set`] checks a
/// value. A number's zero goes to the nearest value the range allows: an
/// integer to its range's bounds, a float to an inclusive limit it passes,
/// or past an exclusive end to the start, or to `end - 1.0` where there is no
/// start (the float just below `end` where `end - 1.0` rounds to `end`). An
/// `f32` field's value is then the nearest `f32` inside the range, since
/// a limit such as `0.7` lies between two `f32`s. A value that still does
/// not fit, such as a struct whose own defaults break its fields' ranges,
/// or in a schema built by hand a number whose range its type cannot hold
/// (the derive refuses such a range at compile time), is refused.
fn new_value(
    item: &FieldType,
    constraints: &Constraints,
    path: &ParamPath,
) -> Result<Value, ParamsError> {
    let value = match (item, constraints.range) {
        (FieldType::Integer { min, max }, Some(range)) => {
            let (lo, hi) = integer_bounds(*min, *max, Some(range));
            integer_value(0i128.max(lo).min(hi))
        }
        (FieldType::Float { width }, Some(range)) => {
            let mut x = 0.0;
            if let Some(start) = range.start {
                x = f64::max(x, start.as_f64());
            }
            if let Some(end) = range.end {
                let end = end.as_f64();
                if range.end_inclusive && x > end {
                    x = end;
                } else if !range.end_inclusive && x >= end {
                    x = match range.start {
                        Some(start) => start.as_f64(),
                        None if end - 1.0 < end => end - 1.0,
                        None => end.next_down(),
                    };
                }
            }
            // Written by the field type's own writer, which writes a
            // non-finite number as "inf" or "-inf" where `Value::from` would
            // write null.
            match width {
                FloatWidth::F32 => nearest_f32_in(x, range).to_field_value(),
                FloatWidth::F64 => x.to_field_value(),
            }
        }
        _ => item.default_value(),
    };
    checked(item, constraints, &value, None, false, path).map_err(|error| {
        cannot_edit(
            path,
            &format!("the new value would not fit its field: {error}"),
        )
    })
}

/// The `f32` nearest `x`, moved one step inward where rounding took it past
/// one of `range`'s limits.
fn nearest_f32_in(x: f64, range: Range) -> f32 {
    let mut y = x as f32;
    if range
        .start
        .is_some_and(|start| f64::from(y) < start.as_f64())
    {
        y = y.next_up();
    }
    if let Some(end) = range.end {
        let end = end.as_f64();
        if f64::from(y) > end || (!range.end_inclusive && f64::from(y) == end) {
            y = y.next_down();
        }
    }
    y
}

/// The error for an index past a list's end.
fn no_element(path: &ParamPath, len: usize, index: usize) -> ParamsError {
    cannot_edit(
        path,
        &format!(
            "the list has {}, so it has no element {index}",
            super::text::count(len, "element")
        ),
    )
}

/// The target's field type, or the item type of a set optional, which a
/// variant or list edit at the same path acts on.
fn through_set_optional<'t>(target: &'t Target, current: Option<&Value>) -> &'t FieldType {
    match &target.field_type {
        FieldType::Optional(item) if current.is_some_and(|v| !v.is_null()) => item,
        field_type => field_type,
    }
}

/// The value at `path`, if every step of it is there.
pub(crate) fn lookup<'v>(value: &'v Value, path: &ParamPath) -> Option<&'v Value> {
    path.segments()
        .iter()
        .try_fold(value, |value, segment| match segment {
            PathSegment::Key(key) => value.get(key),
            PathSegment::Index(index) => value.get(index),
        })
}

/// The value at `path`, made where it is missing from `missing`, a value per
/// step. [`resolve`] has checked that each key is a field of an object and each
/// index is in its list.
fn slot<'v>(value: &'v mut Value, path: &ParamPath, missing: &[Value]) -> &'v mut Value {
    let mut value = value;
    for (segment, missing) in path.segments().iter().zip(missing) {
        value = match segment {
            PathSegment::Key(key) => {
                if !value.is_object() {
                    *value = Value::Object(Map::new());
                }
                match value {
                    Value::Object(map) => map.entry(key.clone()).or_insert_with(|| missing.clone()),
                    _ => unreachable!("made an object above"),
                }
            }
            PathSegment::Index(index) => match value {
                Value::Array(elements) if *index < elements.len() => &mut elements[*index],
                _ => unreachable!("resolve checked the index"),
            },
        };
    }
    value
}

/// The field `path` names in a value of `root`, the struct's own field type.
/// The field type is cloned at each step, since the params of an op choice
/// are a [`Schema`] that no [`FieldType`] in `root` holds as a struct.
pub(crate) fn resolve(
    root: &FieldType,
    value: &Value,
    path: &ParamPath,
) -> Result<Target, ParamsError> {
    let mut target = Target {
        field_type: root.clone(),
        constraints: Constraints::default(),
        default: Some(root.default_value()),
        current: Some(value.clone()),
        given_only: false,
        is_params: false,
        missing: Vec::new(),
    };
    let mut at = ParamPath::root();
    for segment in path.segments() {
        if let FieldType::Optional(item) = &target.field_type {
            if target.current.as_ref().is_none_or(Value::is_null) {
                return Err(cannot_edit(&at, "the optional value is not set"));
            }
            target.field_type = (**item).clone();
            target.given_only = false;
        }
        let current = target.current.as_ref();
        let next = match (segment, &target.field_type) {
            (PathSegment::Key(key), FieldType::Struct(schema)) => {
                let field = field_of(schema, key, &at, false)?;
                step(field, target.default.as_ref(), target.given_only)
            }
            (PathSegment::Key(key), FieldType::TaggedVariant { variants }) => {
                let current = current.unwrap_or(&Value::Null);
                let variant = &variants[selected_variant(variants, current, &at)?];
                let field = field_of(&variant.fields, key, &at, true)?;
                // The enclosing field's default holds the field's where it
                // is of the same variant.
                let default = target.default.as_ref().map(|default| {
                    let same = default.get("kind").and_then(Value::as_str) == Some(variant.name);
                    if same {
                        default
                    } else {
                        &Value::Null
                    }
                });
                step(field, default, false)
            }
            (PathSegment::Key(key), FieldType::OpChoice(choice)) if key == "params" => {
                let current = current.unwrap_or(&Value::Null);
                let member = &choice.members[selected_member(choice, current, &at)?];
                // A reset of the params gives those of the field's default
                // where it names the same member, and else the member's own.
                let default = target.default.as_ref().map(|default| {
                    match default.get("op").and_then(Value::as_str) {
                        Some(op) if op == member.id => default
                            .get("params")
                            .cloned()
                            .unwrap_or_else(|| Value::Object(Map::new())),
                        _ => Value::Object(Map::new()),
                    }
                });
                Target {
                    field_type: FieldType::Struct(member.params.clone()),
                    constraints: Constraints::default(),
                    default,
                    current: Some(Value::Object(Map::new())),
                    given_only: true,
                    is_params: true,
                    missing: Vec::new(),
                }
            }
            (PathSegment::Key(key), FieldType::OpChoice(_)) => {
                return Err(cannot_edit(
                    &at.key(key),
                    "an op choice is edited at its `params`, and its op is chosen with \
                     `SelectOp`",
                ));
            }
            (PathSegment::Index(index), FieldType::List(item)) => {
                let len = current.and_then(Value::as_array).map_or(0, Vec::len);
                if *index >= len {
                    return Err(no_element(&at, len, *index));
                }
                Target {
                    field_type: (**item).clone(),
                    constraints: target.constraints,
                    default: None,
                    current: None,
                    given_only: false,
                    is_params: false,
                    missing: Vec::new(),
                }
            }
            (PathSegment::Key(key), _) => {
                return Err(cannot_edit(
                    &at.key(key),
                    "the value here is not a struct or a tagged variant, so it has no fields",
                ));
            }
            (PathSegment::Index(index), _) => {
                return Err(cannot_edit(
                    &at.index(*index),
                    "the value here is not a list, so it has no elements",
                ));
            }
        };
        let found = current.and_then(|v| match segment {
            PathSegment::Key(key) => v.get(key),
            PathSegment::Index(index) => v.get(index),
        });
        let mut missing = std::mem::take(&mut target.missing);
        // A missing group is made with only the key the edit gives it; what
        // is read whole is made whole.
        missing.push(match &next.field_type {
            FieldType::Struct(_) => Value::Object(Map::new()),
            _ => next.current.clone().unwrap_or(Value::Null),
        });
        target = Target {
            current: found.cloned().or(next.current),
            missing,
            ..next
        };
        at = match segment {
            PathSegment::Key(key) => at.key(key),
            PathSegment::Index(index) => at.index(*index),
        };
    }
    Ok(target)
}

/// The target of `field` of a group whose default is `group`, `None` inside a
/// list element. The field's default is the one the group's has, and its own
/// where the group's has none.
fn step(field: &Field, group: Option<&Value>, given_only: bool) -> Target {
    let default = group.map(|group| group.get(field.name).unwrap_or(&field.default));
    Target {
        field_type: field.field_type.clone(),
        constraints: field.constraints(),
        default: default.cloned(),
        current: Some(field.default.clone()),
        given_only,
        is_params: false,
        missing: Vec::new(),
    }
}

/// The field `key` of `schema`, a struct's or, with `variant`, a tagged
/// variant's, whose object also takes `kind`.
fn field_of<'s>(
    schema: &'s Schema,
    key: &str,
    at: &ParamPath,
    variant: bool,
) -> Result<&'s Field, ParamsError> {
    schema
        .field(key)
        .ok_or_else(|| unknown_key(schema, key, at, variant))
}

fn unknown_key(schema: &Schema, key: &str, at: &ParamPath, variant: bool) -> ParamsError {
    let known = variant
        .then_some("kind")
        .into_iter()
        .chain(schema.fields.iter().map(|f| f.name))
        .collect();
    ParamsError::new(at.key(key), ParamsErrorKind::UnknownKey { known })
}

/// The index of the variant a tagged variant's value names, or why it names
/// none.
pub(crate) fn selected_variant(
    variants: &[Variant],
    value: &Value,
    path: &ParamPath,
) -> Result<usize, ParamsError> {
    let names: Vec<&'static str> = variants.iter().map(|v| v.name).collect();
    let Some(map) = value.as_object() else {
        return Err(wrong_type(path, "an object", value));
    };
    let Some(kind) = map.get("kind") else {
        return Err(ParamsError::new(
            path.clone(),
            ParamsErrorKind::MissingKind { valid: names },
        ));
    };
    let Some(kind) = kind.as_str() else {
        return Err(wrong_type(
            &path.key("kind"),
            &format!("a string, one of {}", quoted_list(&names)),
            kind,
        ));
    };
    names.iter().position(|name| *name == kind).ok_or_else(|| {
        ParamsError::new(
            path.key("kind"),
            ParamsErrorKind::UnknownVariant {
                got: kind.to_owned(),
                valid: names,
            },
        )
    })
}

/// The index of the member an op choice's value names, or why it names none.
pub(super) fn selected_member(
    choice: &OpChoiceType,
    value: &Value,
    path: &ParamPath,
) -> Result<usize, ParamsError> {
    let Some(map) = value.as_object() else {
        return Err(wrong_type(path, "an object", value));
    };
    let Some(op) = map.get("op") else {
        return Err(ParamsError::new(
            path.clone(),
            ParamsErrorKind::MissingOp {
                valid: choice.ids(),
            },
        ));
    };
    let Some(op) = op.as_str() else {
        return Err(wrong_type(
            &path.key("op"),
            &format!("a string, one of {}", quoted_list(&choice.ids())),
            op,
        ));
    };
    choice
        .members
        .iter()
        .position(|member| member.id == op)
        .ok_or_else(|| {
            ParamsError::new(
                path.key("op"),
                ParamsErrorKind::UnknownOp {
                    got: op.to_owned(),
                    valid: choice.ids(),
                },
            )
        })
}

/// `new` checked against a field of type `field_type`, in the form
/// [`ValueField::to_field_value`] writes:
/// an integer given as `3.0` is `3`, a float given as `3` is `3.0`. A
/// struct's keys are merged into `current`, or into the struct's defaults
/// where `current` is not an object; a tagged variant's object is taken
/// whole, with its missing fields at their defaults, and so is an op
/// choice's. With `given_only`, as under an op choice's params, a struct with
/// no `current` starts empty instead, so the result has only the keys given.
pub(crate) fn checked(
    field_type: &FieldType,
    constraints: &Constraints,
    new: &Value,
    current: Option<&Value>,
    given_only: bool,
    path: &ParamPath,
) -> Result<Value, ParamsError> {
    match field_type {
        FieldType::Bool => new
            .as_bool()
            .map(Value::Bool)
            .ok_or_else(|| wrong_type(path, "a boolean", new)),
        FieldType::Integer { min, max } => {
            let i = integer_of(new, path, *min, *max)?;
            match constraints.range {
                Some(range) if !range.contains_integer(i) => Err(out_of_range(path, i, range)),
                _ => Ok(integer_value(i)),
            }
        }
        // Read as the Rust type reads it, so an `f32` field stores the value
        // its `f32` holds, written as `to_field_value` writes it.
        FieldType::Float {
            width: FloatWidth::F32,
        } => {
            let x = f32::from_field_value(new, path)?;
            x.check_field(constraints, path)?;
            Ok(x.to_field_value())
        }
        FieldType::Float {
            width: FloatWidth::F64,
        } => {
            let x = f64::from_field_value(new, path)?;
            x.check_field(constraints, path)?;
            Ok(x.to_field_value())
        }
        FieldType::String => new
            .as_str()
            .map(|s| Value::String(s.to_owned()))
            .ok_or_else(|| wrong_type(path, "a string", new)),
        FieldType::Enum { variants } => {
            let names: Vec<&'static str> = variants.iter().map(|v| v.name).collect();
            let Some(name) = new.as_str() else {
                return Err(wrong_type(
                    path,
                    &format!("a string, one of {}", quoted_list(&names)),
                    new,
                ));
            };
            if names.contains(&name) {
                Ok(new.clone())
            } else {
                Err(ParamsError::new(
                    path.clone(),
                    ParamsErrorKind::UnknownVariant {
                        got: name.to_owned(),
                        valid: names,
                    },
                ))
            }
        }
        FieldType::Struct(schema) => {
            let Some(new) = new.as_object() else {
                return Err(wrong_type(path, "an object", new));
            };
            let mut out: Map<String, Value> = match current {
                Some(Value::Object(current)) => current.clone(),
                _ if given_only => Map::new(),
                _ => schema
                    .fields
                    .iter()
                    .map(|f| (f.name.to_owned(), f.default.clone()))
                    .collect(),
            };
            for (key, item) in new {
                let field = field_of(schema, key, path, false)?;
                let merged = checked(
                    &field.field_type,
                    &field.constraints(),
                    item,
                    out.get(key),
                    given_only,
                    &path.key(key),
                )?;
                out.insert(key.clone(), merged);
            }
            Ok(Value::Object(out))
        }
        FieldType::Optional(item) => match new {
            Value::Null => Ok(Value::Null),
            // Read whole, so it is written whole.
            _ => checked(item, constraints, new, current, false, path),
        },
        FieldType::List(item) => {
            let Some(elements) = new.as_array() else {
                return Err(wrong_type(path, "a list", new));
            };
            elements
                .iter()
                .enumerate()
                .map(|(i, element)| {
                    checked(item, constraints, element, None, false, &path.index(i))
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Array)
        }
        FieldType::PerElement { element, item } => checked(
            &as_list(*element, item),
            constraints,
            new,
            current,
            given_only,
            path,
        ),
        FieldType::TaggedVariant { variants } => {
            let variant = &variants[selected_variant(variants, new, path)?];
            let map = new
                .as_object()
                .ok_or_else(|| wrong_type(path, "an object", new))?;
            if let Some(key) = map
                .keys()
                .find(|key| *key != "kind" && variant.fields.field(key).is_none())
            {
                return Err(unknown_key(&variant.fields, key, path, true));
            }
            let mut out = Map::new();
            out.insert("kind".to_owned(), Value::String(variant.name.to_owned()));
            for field in &variant.fields.fields {
                let value = match map.get(field.name) {
                    Some(item) => checked(
                        &field.field_type,
                        &field.constraints(),
                        item,
                        None,
                        false,
                        &path.key(field.name),
                    )?,
                    None => field.default.clone(),
                };
                out.insert(field.name.to_owned(), value);
            }
            Ok(Value::Object(out))
        }
        FieldType::OpChoice(choice) => {
            let member = &choice.members[selected_member(choice, new, path)?];
            let map = new
                .as_object()
                .ok_or_else(|| wrong_type(path, "an object", new))?;
            if let Some(key) = map.keys().find(|key| *key != "op" && *key != "params") {
                return Err(ParamsError::new(
                    path.key(key),
                    ParamsErrorKind::UnknownKey {
                        known: vec!["op", "params"],
                    },
                ));
            }
            // Only the params given are kept: an op may do something else
            // where a param is given than where it is left out.
            let params = match map.get("params") {
                Some(params) => checked(
                    &FieldType::Struct(member.params.clone()),
                    &Constraints::default(),
                    params,
                    None,
                    true,
                    &path.key("params"),
                )?,
                None => Value::Object(Map::new()),
            };
            let mut out = Map::new();
            out.insert("op".to_owned(), Value::String(member.id.to_owned()));
            out.insert("params".to_owned(), params);
            Ok(Value::Object(out))
        }
    }
}

fn out_of_range(path: &ParamPath, value: i128, range: Range) -> ParamsError {
    ParamsError::new(
        path.clone(),
        ParamsErrorKind::OutOfRange {
            value: value.to_string(),
            range,
        },
    )
}
