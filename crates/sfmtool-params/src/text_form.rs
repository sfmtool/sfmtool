// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The text form of a settings value, for a command line: `KEY=VALUE` pairs
//! separated by commas, a dotted key naming a nested setting, and for an op
//! choice the op's id in front. `specs/params.md` § "The text form" defines
//! it.
//!
//! A key's field type comes from the schema, so a value's spelling is read as
//! that type, and each pair is one [`Edit`] of the schema's defaults: a type,
//! range or name that does not fit is refused by the checks an edit of a
//! property sheet goes through, with the key's path.

use serde_json::{Map, Value};

use crate::doc_text::plain_paragraph;
use crate::error::{ParamPath, ParamsError, ParamsErrorKind, PathSegment};
use crate::field::wrong_type;
use crate::json::integer_value;
use crate::per_element::as_list;
use crate::schema::{Field, FieldType, OpChoiceType, Schema};
use crate::sheet::{apply_edit, lookup, resolve, Edit};

/// A pair of the text: its key, and its value as it was written.
struct Pair {
    path: ParamPath,
    value: Written,
}

/// A setting the text gives.
struct Given {
    path: ParamPath,
    /// The JSON object it is written as, whose keys are the ones it gives.
    group: Option<Value>,
}

/// A value as the text wrote it.
enum Written {
    /// Bare text up to the next comma, read as the field's type.
    Bare(String),
    /// JSON: text that starts with `[`, `{` or `"`, which may hold commas.
    Json(Value),
}

impl Schema {
    /// The settings value `text` writes: `KEY=VALUE` pairs separated by
    /// commas, over the schema's defaults. The result has every key, and
    /// [`Params::from_value`](crate::Params::from_value) reads it.
    ///
    /// # Errors
    ///
    /// A [`ParamsError`] at the key's path: a key the struct does not have, a
    /// value that is not of the field's type or is outside its range, a key
    /// given twice, or a pair that is not `KEY=VALUE`.
    ///
    /// ```
    /// # use sfmtool_params::{serde_json::json, Params};
    /// # #[derive(Debug, Clone, Params)]
    /// # struct SearchOptions { window: u32, limit: Option<f64>, radii: Vec<f64> }
    /// # impl Default for SearchOptions {
    /// #     fn default() -> Self { Self { window: 7, limit: Some(2.0), radii: vec![] } }
    /// # }
    /// assert_eq!(
    ///     SearchOptions::schema().parse_text("limit=none,radii=[1,2.5]").unwrap(),
    ///     json!({ "window": 7, "limit": null, "radii": [1.0, 2.5] }),
    /// );
    /// ```
    pub fn parse_text(&self, text: &str) -> Result<Value, ParamsError> {
        self.parse_pairs(split(text)?).map(|(value, _)| value)
    }

    /// As [`Self::parse_text`], but with only the settings `text` gives: each
    /// key it names, a JSON group with the keys it holds and no other, and the
    /// whole of an optional group, a tagged variant or an op choice it sets a
    /// key inside, since those are read whole.
    ///
    /// # Errors
    ///
    /// As [`Self::parse_text`].
    pub fn parse_given_text(&self, text: &str) -> Result<Value, ParamsError> {
        let (value, given) = self.parse_pairs(split(text)?)?;
        let root = FieldType::Struct(self.clone());
        let mut out = Value::Object(Map::new());
        for Given { path, group } in given {
            let mut whole = path.clone();
            for prefix in prefixes(&path) {
                if !matches!(
                    resolve(&root, &value, &prefix)?.field_type,
                    FieldType::Struct(_)
                ) {
                    whole = prefix;
                    break;
                }
            }
            let mut at = &mut out;
            for segment in whole.segments() {
                let PathSegment::Key(key) = segment else {
                    break;
                };
                if at.is_null() {
                    *at = Value::Object(Map::new());
                }
                at = &mut at[key.as_str()];
            }
            *at = match group {
                Some(group) if whole == path => group,
                _ => lookup(&value, &whole).cloned().unwrap_or(Value::Null),
            };
        }
        Ok(out)
    }

    /// Every setting as the text form writes it: a line `KEY=DEFAULT` with
    /// what the setting takes, and under it the first paragraph of its doc
    /// comment. The keys of a nested struct and of a tagged variant are listed
    /// with their dots.
    pub fn describe_text(&self) -> String {
        let mut out = String::new();
        describe_fields(self, &self.default_value(), "", "", &mut out);
        out
    }

    /// The schema's defaults with `pairs` applied, and what the pairs give.
    fn parse_pairs(&self, mut pairs: Vec<Pair>) -> Result<(Value, Vec<Given>), ParamsError> {
        // A group's own value is applied before the values inside it, so the
        // order the pairs are written in does not matter.
        pairs.sort_by_key(|pair| pair.path.segments().len());
        let whole: Vec<ParamPath> = pairs
            .iter()
            .filter(|pair| matches!(&pair.value, Written::Json(Value::Object(_))))
            .map(|pair| pair.path.clone())
            .collect();
        let root = FieldType::Struct(self.clone());
        let mut value = self.default_value();
        let mut given: Vec<Given> = Vec::new();
        let mut cleared: Vec<ParamPath> = Vec::new();
        for Pair { path, value: text } in pairs {
            if let Some(group) = whole.iter().find(|group| is_under(&path, group)) {
                return Err(bad_text(
                    &path,
                    &format!("`{group}` is given a whole value, so no key under it is taken"),
                ));
            }
            // A key inside an optional group that is off turns it on.
            for prefix in prefixes(&path) {
                let field_type = resolve(&root, &value, &prefix)?.field_type;
                if !matches!(field_type, FieldType::Optional(_)) || !is_null(&value, &prefix) {
                    continue;
                }
                if cleared.contains(&prefix) {
                    return Err(bad_text(
                        &path,
                        &format!("`{prefix}` is set to none, so no key under it is taken"),
                    ));
                }
                apply_edit(self, &mut value, &prefix, Edit::SetPresent(true))?;
            }
            // `window.kind=gaussian` is `window=gaussian`, and `normal.op=…`
            // is `normal=…`.
            let path = selector_owner(&root, &value, &path)?.unwrap_or(path);
            if given.iter().any(|given| given.path == path) {
                return Err(bad_text(&path, "given twice"));
            }
            given.push(Given {
                path: path.clone(),
                group: match &text {
                    Written::Json(json @ Value::Object(_)) => Some(json.clone()),
                    _ => None,
                },
            });

            let field_type = resolve(&root, &value, &path)?.field_type;
            let (item, optional) = match &field_type {
                FieldType::Optional(item) => (&**item, true),
                other => (other, false),
            };
            let edit = match text {
                Written::Json(json) => Edit::Set(json),
                Written::Bare(text) if optional && text == "none" => {
                    cleared.push(path.clone());
                    Edit::Set(Value::Null)
                }
                Written::Bare(text) => {
                    let edit = bare_edit(item, text, &path)?;
                    let selects = matches!(edit, Edit::SelectVariant(_) | Edit::SelectOp(_));
                    if selects && optional && is_null(&value, &path) {
                        apply_edit(self, &mut value, &path, Edit::SetPresent(true))?;
                    }
                    edit
                }
            };
            apply_edit(self, &mut value, &path, edit)?;
        }
        Ok((value, given))
    }
}

impl OpChoiceType {
    /// The op choice `text` writes: `[OP][,KEY=VALUE]…`, the member's id and
    /// then its params as [`Schema::parse_text`] reads them. With no op the
    /// pairs are the default member's. The value's `params` holds the params
    /// the text gives and no other, which
    /// [`OpChoice::given`](crate::OpChoice::given) then keeps.
    ///
    /// # Errors
    ///
    /// A [`ParamsError`] at `op` for an id that is not a member, listing the
    /// members, and as [`Schema::parse_text`] at a key's path under the
    /// member's params.
    pub fn parse_text(&self, text: &str) -> Result<Value, ParamsError> {
        let (first, rest) = match text.split_once(',') {
            Some((first, rest)) => (first, rest),
            None => (text, ""),
        };
        let first = first.trim();
        let (id, pairs) = if first.is_empty() || first.contains('=') {
            (self.default, text)
        } else {
            (first, rest)
        };
        let member = self.member(id).ok_or_else(|| {
            ParamsError::new(
                ParamPath::root().key("op"),
                ParamsErrorKind::UnknownOp {
                    got: id.to_owned(),
                    valid: self.ids(),
                },
            )
        })?;
        let mut out = Map::new();
        out.insert("op".to_owned(), Value::String(member.id.to_owned()));
        out.insert("params".to_owned(), member.params.parse_given_text(pairs)?);
        Ok(Value::Object(out))
    }
}

fn bad_text(path: &ParamPath, reason: &str) -> ParamsError {
    ParamsError::new(
        path.clone(),
        ParamsErrorKind::BadText {
            reason: reason.to_owned(),
        },
    )
}

/// The pairs of `text`, blank ones left out.
fn split(text: &str) -> Result<Vec<Pair>, ParamsError> {
    let mut pairs = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let end = rest.find(['=', ',']).unwrap_or(rest.len());
        let key = rest[..end].trim();
        if !rest[end..].starts_with('=') {
            if !key.is_empty() {
                return Err(bad_text(
                    &ParamPath::root().key(key),
                    "no value; a setting is written KEY=VALUE",
                ));
            }
            rest = rest.get(end + 1..).unwrap_or("");
            continue;
        }
        let path = key
            .split('.')
            .fold(ParamPath::root(), |path, part| path.key(part.trim()));
        if path
            .segments()
            .iter()
            .any(|s| matches!(s, PathSegment::Key(key) if key.is_empty()))
        {
            return Err(bad_text(
                &ParamPath::root().key(&rest[..end]),
                "not a key; a key is the setting's name, a nested one's names joined with dots",
            ));
        }
        rest = rest[end + 1..].trim_start();
        let value = if rest.starts_with(['[', '{', '"']) {
            let mut values = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
            let json = match values.next() {
                Some(Ok(json)) => json,
                Some(Err(e)) => return Err(bad_text(&path, &format!("not valid JSON: {e}"))),
                None => return Err(bad_text(&path, "not valid JSON")),
            };
            rest = rest[values.byte_offset()..].trim_start();
            if !rest.is_empty() && !rest.starts_with(',') {
                return Err(bad_text(
                    &path,
                    &format!("the value goes on after its JSON ends, at {rest:?}"),
                ));
            }
            Written::Json(json)
        } else {
            let end = rest.find(',').unwrap_or(rest.len());
            let bare = rest[..end].trim().to_owned();
            rest = &rest[end..];
            if bare.is_empty() {
                return Err(bad_text(&path, "no value; a setting is written KEY=VALUE"));
            }
            Written::Bare(bare)
        };
        rest = rest.strip_prefix(',').unwrap_or("");
        pairs.push(Pair { path, value });
    }
    Ok(pairs)
}

/// The paths of the groups `path` is in, the outermost first.
fn prefixes(path: &ParamPath) -> Vec<ParamPath> {
    let mut at = ParamPath::root();
    let mut out = Vec::new();
    for segment in path.segments() {
        if !at.is_root() {
            out.push(at.clone());
        }
        at = match segment {
            PathSegment::Key(key) => at.key(key),
            PathSegment::Index(index) => at.index(*index),
        };
    }
    out
}

fn is_under(path: &ParamPath, group: &ParamPath) -> bool {
    path.segments().len() > group.segments().len() && path.segments().starts_with(group.segments())
}

fn is_null(value: &Value, path: &ParamPath) -> bool {
    lookup(value, path).is_none_or(Value::is_null)
}

/// The path of the tagged variant or op choice whose `kind` or `op` `path`
/// names, or `None` where it names an ordinary field.
fn selector_owner(
    root: &FieldType,
    value: &Value,
    path: &ParamPath,
) -> Result<Option<ParamPath>, ParamsError> {
    let (Some(PathSegment::Key(last)), Some(parent)) =
        (path.segments().last(), prefixes(path).pop())
    else {
        return Ok(None);
    };
    let field_type = match resolve(root, value, &parent)?.field_type {
        FieldType::Optional(item) => *item,
        other => other,
    };
    let selects = match field_type {
        FieldType::TaggedVariant { .. } => last == "kind",
        FieldType::OpChoice(_) => last == "op",
        _ => false,
    };
    Ok(selects.then_some(parent))
}

/// The edit bare `text` makes to a field of type `field_type`.
fn bare_edit(field_type: &FieldType, text: String, path: &ParamPath) -> Result<Edit, ParamsError> {
    let value = match field_type {
        FieldType::Bool => match text.to_ascii_lowercase().as_str() {
            "on" | "true" | "yes" | "1" => Value::Bool(true),
            "off" | "false" | "no" | "0" => Value::Bool(false),
            _ => return Err(wrong_type(path, "on or off", &Value::String(text))),
        },
        FieldType::Integer { .. } => match (text.parse::<i128>(), text.parse::<f64>()) {
            (Ok(i), _) => integer_value(i),
            (_, Ok(x)) if x.is_finite() => Value::from(x),
            _ => Value::String(text),
        },
        // `parse` reads other spellings of the non-finite values, and an
        // overflowing number as an infinity; only the wire's three words name
        // one.
        FieldType::Float { .. } => match text.parse::<f64>() {
            Ok(x) if x.is_finite() => Value::from(x),
            _ => Value::String(text),
        },
        FieldType::TaggedVariant { .. } => return Ok(Edit::SelectVariant(text)),
        FieldType::OpChoice(_) => return Ok(Edit::SelectOp(text)),
        FieldType::Struct(schema) => {
            let keys: Vec<String> = schema
                .fields
                .iter()
                .map(|field| format!("`{}`", path.key(field.name)))
                .collect();
            return Err(bad_text(
                path,
                &format!(
                    "a group of settings, which takes no value of its own; its keys are {}",
                    keys.join(", ")
                ),
            ));
        }
        FieldType::List(_) | FieldType::PerElement { .. } => {
            return Err(bad_text(
                path,
                &format!("a list is written [A,B,…], got {text:?}"),
            ))
        }
        FieldType::String | FieldType::Enum { .. } | FieldType::Optional(_) => Value::String(text),
    };
    Ok(Edit::Set(value))
}

/// A default as the text form writes it.
fn value_text(field_type: &FieldType, value: &Value) -> String {
    match (field_type, value) {
        (_, Value::Null) => "none".to_owned(),
        (FieldType::Optional(item), _) => value_text(item, value),
        (FieldType::Bool, _) => if value == &Value::Bool(true) {
            "on"
        } else {
            "off"
        }
        .to_owned(),
        (FieldType::TaggedVariant { .. }, _) => selector_text(value, "kind"),
        (FieldType::OpChoice(_), _) => selector_text(value, "op"),
        // Bare, unless reading it bare would end it early or read it as
        // something else.
        (_, Value::String(s))
            if !s.is_empty()
                && s != "none"
                && s.trim() == s
                && !s.contains(',')
                && !s.starts_with(['[', '{', '"']) =>
        {
            s.clone()
        }
        (FieldType::Enum { .. }, Value::String(s)) => s.clone(),
        _ => value.to_string(),
    }
}

fn selector_text(value: &Value, key: &str) -> String {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

/// Writes the lines of `schema`'s fields, whose defaults are in `defaults`,
/// under the key prefix `prefix`. `note` ends each line's description.
fn describe_fields(schema: &Schema, defaults: &Value, prefix: &str, note: &str, out: &mut String) {
    for field in &schema.fields {
        let default = defaults.get(field.name).unwrap_or(&field.default);
        let key = format!("{prefix}{}", field.name);
        describe_field(field, default, &key, note, out);
    }
}

fn describe_field(field: &Field, default: &Value, key: &str, note: &str, out: &mut String) {
    let (item, optional) = match &field.field_type {
        FieldType::Optional(item) => (&**item, true),
        other => (other, false),
    };
    let nested = format!("{key}.");
    if let (FieldType::Struct(schema), false) = (item, optional) {
        return describe_fields(schema, default, &nested, note, out);
    }
    let shown = match (item, default) {
        // A group that can be turned off: its keys are listed below, and
        // the empty object is the group at its defaults.
        (FieldType::Struct(_), Value::Object(_)) => "{}".to_owned(),
        _ => value_text(&field.field_type, default),
    };
    let mut takes = takes_text(item);
    if optional {
        takes.push_str(" or none");
    }
    if field.allow_non_finite {
        takes.push_str(", or inf, -inf or nan");
    }
    if let Some(range) = field.range {
        takes.push_str(&format!(", {range}"));
    }
    if let Some(unit) = field.unit {
        takes.push_str(&format!(", {unit}"));
    }
    out.push_str(&format!("{key}={shown}  ({takes}{note})\n"));
    let doc = plain_paragraph(field.doc);
    if !doc.is_empty() {
        out.push_str(&format!("    {doc}\n"));
    }
    match item {
        FieldType::Struct(schema) => {
            let defaults = match default {
                Value::Null => schema.default_value(),
                set => set.clone(),
            };
            describe_fields(schema, &defaults, &nested, note, out);
        }
        FieldType::TaggedVariant { variants } => {
            let selected = default.get("kind").and_then(Value::as_str);
            for variant in variants.iter().filter(|v| !v.good_for.is_empty()) {
                out.push_str(&format!("    {}: {}\n", variant.name, variant.good_for));
            }
            for variant in variants {
                let defaults = if selected == Some(variant.name) {
                    default.clone()
                } else {
                    variant.default_value()
                };
                let note = format!("{note}; with {key}={}", variant.name);
                describe_fields(&variant.fields, &defaults, &nested, &note, out);
            }
        }
        _ => {}
    }
}

/// What a field type takes, in a few words.
fn takes_text(field_type: &FieldType) -> String {
    let names = |variants: &[crate::Variant]| {
        let names: Vec<&str> = variants.iter().map(|v| v.name).collect();
        names.join("|")
    };
    match field_type {
        FieldType::Bool => "on|off".to_owned(),
        FieldType::Integer { .. } => "integer".to_owned(),
        FieldType::Float { .. } => "number".to_owned(),
        FieldType::String => "text".to_owned(),
        FieldType::Enum { variants } | FieldType::TaggedVariant { variants } => names(variants),
        FieldType::Struct(_) => "group".to_owned(),
        FieldType::Optional(item) => format!("{} or none", takes_text(item)),
        FieldType::List(item) => format!("list of {}, as [A,B]", takes_text(item)),
        FieldType::PerElement { element, item } => takes_text(&as_list(*element, item)),
        FieldType::OpChoice(choice) => choice.ids().join("|"),
    }
}
