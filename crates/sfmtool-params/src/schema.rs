// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The description of a settings struct: its fields, their field types and
//! what each takes.

use std::fmt;

use serde_json::{Map, Value};

use crate::element::ElementType;

/// The fields of a settings struct, in declaration order. A field marked
/// `#[param(skip)]` is not among them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Schema {
    /// The fields, in the order the struct declares them.
    pub fields: Vec<Field>,
}

impl Schema {
    /// The field with wire name `name`.
    pub fn field(&self, name: &str) -> Option<&Field> {
        self.fields.iter().find(|field| field.name == name)
    }
}

/// One field of a [`Schema`].
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    /// The key the field has in a JSON value: the Rust field name, or its
    /// `#[param(rename = "…")]`.
    pub name: &'static str,
    /// The name a property sheet shows: the field's `#[param(label = "…")]`,
    /// or its wire name in sentence case (`spot_window` is "Spot window").
    pub label: &'static str,
    /// The field's `///` doc comment, its lines joined with newlines and the
    /// whole trimmed; empty when it has none.
    pub doc: &'static str,
    /// What the field holds.
    pub field_type: FieldType,
    /// The value a value missing this field takes, as JSON: the field's value
    /// in the struct's `Default`, and for a field of a tagged variant's
    /// variant, its `#[param(default = …)]` or else its Rust type's
    /// `Default`.
    pub default: Value,
    /// The unit of a number, such as `"px"` or `"deg"`.
    pub unit: Option<&'static str>,
    /// What a number measures, where two quantities share a unit.
    pub quantity: Option<&'static str>,
    /// The values a number may take, for a list or optional number each of
    /// its numbers.
    pub range: Option<Range>,
    /// Whether a float may be infinite or NaN. Where it may, the range holds
    /// for its finite values only.
    pub allow_non_finite: bool,
    /// Whether a number is shown on a logarithmic scale.
    pub log_scale: bool,
    /// Whether the field is shown in the collapsed section of a property
    /// sheet.
    pub advanced: bool,
    /// The condition under which a property sheet shows the field, from
    /// `#[param(show_if = "…")]`; `None` shows it always.
    pub show_if: Option<ShowIf>,
}

/// When a property sheet shows a field: when another field of the same
/// struct, or a field inside one of its struct fields, has a given value.
/// [`Schema::check_conditions`] checks that the field it names exists and
/// can hold the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShowIf {
    /// The field the condition reads, as wire names from the struct that
    /// holds the shown field: `["fit", "sampler"]` for `fit.sampler`.
    pub field: &'static [&'static str],
    /// `None`: shown when that field, a bool, is `true`. `Some(v)`: shown
    /// when that field's wire value is `v`: an enum's variant name, a tagged
    /// variant's `kind`, or a string.
    pub equals: Option<&'static str>,
}

impl Field {
    /// The checks [`ParamField::check_field`](crate::ParamField::check_field)
    /// applies to this field's value.
    pub fn constraints(&self) -> Constraints {
        Constraints {
            range: self.range,
            allow_non_finite: self.allow_non_finite,
        }
    }
}

/// What the schema says a field holds. It is not the field's Rust type:
/// several Rust types have one field type, and the field types are what every
/// surface understands.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum FieldType {
    /// `true` or `false`.
    Bool,
    /// A whole number from `min` to `max` inclusive, the bounds of its Rust
    /// type (0 to 255 for `u8`).
    Integer {
        /// The smallest value the Rust type holds.
        min: i128,
        /// The largest value the Rust type holds.
        max: i128,
    },
    /// A floating-point number. On the wire a non-finite one is one of the
    /// strings `"inf"`, `"-inf"` and `"nan"`, which JSON numbers cannot hold.
    Float {
        /// The precision of its Rust type, which a value set from outside
        /// Rust is rounded to.
        width: FloatWidth,
    },
    /// A string.
    String,
    /// One of a list of names, written as the name.
    Enum {
        /// The names, in declaration order; each one's `fields` is empty.
        variants: Vec<Variant>,
    },
    /// A nested settings struct, shown as a group.
    Struct(Schema),
    /// A value or `null`.
    Optional(Box<FieldType>),
    /// A list of values of one field type.
    List(Box<FieldType>),
    /// A value with one entry per element of the reconstruction a run returned:
    /// per point, per image or per camera. It is the field type of
    /// [`PerElement`](crate::PerElement), which only a report holds, and is
    /// written as a list with one object per element, `{ "index": <the
    /// element>, …fields }`, or `{ "index": <the element>, "value": … }` where
    /// an entry is not a struct.
    PerElement {
        /// What the entries are keyed by.
        element: ElementType,
        /// The field type of each entry.
        item: Box<FieldType>,
    },
    /// An enum whose variants carry their own fields, written as
    /// `{ "kind": <variant>, …fields }`.
    TaggedVariant {
        /// The variants, in declaration order.
        variants: Vec<Variant>,
    },
    /// An op of a family together with that op's own params, written as
    /// `{ "op": <member id>, "params": {…} }`: the field type of
    /// [`OpChoice`](crate::OpChoice).
    OpChoice(OpChoiceType),
}

/// What an [`FieldType::OpChoice`] field offers: the members of one op
/// family, each with the schema of its params, and the member a new value
/// names.
///
/// This crate knows no op. A family's members are supplied, with their
/// schemas, by the [`OpFamily`](crate::OpFamily) the field names, which the
/// registry of ops implements.
#[derive(Clone, Debug, PartialEq)]
pub struct OpChoiceType {
    /// The family's name, such as `"track_normal"`.
    pub family: &'static str,
    /// The id of the member a new value names.
    pub default: &'static str,
    /// The members, in the order the family lists them.
    pub members: Vec<OpChoiceMember>,
}

/// One op an [`OpChoiceType`] offers.
#[derive(Clone, Debug, PartialEq)]
pub struct OpChoiceMember {
    /// The op's id, the value of `"op"`.
    pub id: &'static str,
    /// The name a property sheet shows: the op's title.
    pub label: &'static str,
    /// The op's description, for a tooltip.
    pub doc: &'static str,
    /// What the op is best at, when it does poorly or refuses, and what it
    /// costs beside the others, for a reader choosing between them.
    pub good_for: &'static str,
    /// The schema of the op's params, the value of `"params"`.
    pub params: Schema,
}

impl OpChoiceType {
    /// The member with id `id`.
    pub fn member(&self, id: &str) -> Option<&OpChoiceMember> {
        self.members.iter().find(|member| member.id == id)
    }

    /// The member ids, in order.
    pub fn ids(&self) -> Vec<&'static str> {
        self.members.iter().map(|member| member.id).collect()
    }
}

impl OpChoiceMember {
    /// The member's value with no param given, so each is at its default:
    /// `{ "op": …, "params": {} }`.
    pub fn default_value(&self) -> Value {
        let mut out = Map::new();
        out.insert("op".to_owned(), Value::String(self.id.to_owned()));
        out.insert("params".to_owned(), Value::Object(Map::new()));
        Value::Object(out)
    }
}

impl FieldType {
    /// The value a new value of this field type starts from: what a property
    /// sheet gives a list element it adds or an optional value it sets
    /// ([`Edit::AddElement`](crate::Edit::AddElement),
    /// [`Edit::SetPresent`](crate::Edit::SetPresent)). `false`, `0` (or the
    /// type's bound nearest it), `0.0`, `""`, `null` and `[]` for the types
    /// that have them, as Rust's `Default` gives; a struct's defaults, which
    /// for a struct under an `Option` or a `Vec` are its own `Default`'s; and
    /// for an enum or a tagged variant its first variant, with that
    /// variant's field defaults, since such an enum need not implement
    /// `Default`; and for an op choice its default member with no param
    /// given.
    pub fn default_value(&self) -> Value {
        match self {
            FieldType::Bool => Value::Bool(false),
            FieldType::Integer { min, max } => {
                crate::json::integer_value(0i128.max(*min).min(*max))
            }
            FieldType::Float { .. } => Value::from(0.0),
            FieldType::String => Value::String(String::new()),
            FieldType::Enum { variants } => variants
                .first()
                .map_or(Value::Null, |v| Value::String(v.name.to_owned())),
            FieldType::Struct(schema) => schema.default_value(),
            FieldType::Optional(_) => Value::Null,
            FieldType::List(_) | FieldType::PerElement { .. } => Value::Array(Vec::new()),
            FieldType::TaggedVariant { variants } => {
                variants.first().map_or(Value::Null, Variant::default_value)
            }
            FieldType::OpChoice(choice) => choice
                .member(choice.default)
                .or(choice.members.first())
                .map_or(Value::Null, OpChoiceMember::default_value),
        }
    }
}

impl Schema {
    /// An object of every field's default, in declaration order.
    pub fn default_value(&self) -> Value {
        let mut out = Map::new();
        for field in &self.fields {
            out.insert(field.name.to_owned(), field.default.clone());
        }
        Value::Object(out)
    }
}

impl Variant {
    /// The variant's value with each field at its default: `{ "kind": …,
    /// …fields }`.
    pub fn default_value(&self) -> Value {
        let mut out = Map::new();
        out.insert("kind".to_owned(), Value::String(self.name.to_owned()));
        for field in &self.fields.fields {
            out.insert(field.name.to_owned(), field.default.clone());
        }
        Value::Object(out)
    }
}

/// The precision of a [`FieldType::Float`]: its Rust type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatWidth {
    /// `f32`.
    F32,
    /// `f64`.
    F64,
}

/// A variant of an [`FieldType::Enum`] or a [`FieldType::TaggedVariant`].
#[derive(Clone, Debug, PartialEq)]
pub struct Variant {
    /// The variant's wire name: snake case of the Rust name, or its
    /// `#[param(rename = "…")]`.
    pub name: &'static str,
    /// The name a property sheet shows: the variant's `#[param(label =
    /// "…")]`, or its wire name in sentence case.
    pub label: &'static str,
    /// The variant's doc comment, joined and trimmed as a field's is.
    pub doc: &'static str,
    /// What the variant is best at, when it does poorly, and what it costs
    /// beside the others, for a reader choosing between them: its
    /// `#[param(good_for = "…")]`, which the derive requires of a variant
    /// that has settings; otherwise it can be empty.
    pub good_for: &'static str,
    /// The variant's fields; empty for a variant that carries none. Each
    /// defaults to its `#[param(default = …)]`, or else to its Rust type's
    /// `Default`.
    pub fields: Schema,
}

/// One end of a [`Range`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limit {
    /// A whole number, the limit of an integer field.
    Integer(i128),
    /// A floating-point number, the limit of a float field.
    Float(f64),
}

impl Limit {
    /// The limit as a float, rounded where an integer has more digits than an
    /// `f64` holds.
    pub fn as_f64(self) -> f64 {
        match self {
            Limit::Integer(i) => i as f64,
            Limit::Float(x) => x,
        }
    }
}

impl fmt::Display for Limit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Limit::Integer(i) => write!(f, "{i}"),
            // `{:?}` keeps the `.0` of a whole float, so `0.0..=90.0` reads
            // as the attribute spelled it.
            Limit::Float(x) => write!(f, "{x:?}"),
        }
    }
}

/// The values a number may take, as Rust's range syntax writes them: the
/// start, where there is one, is inclusive, and the end inclusive (`a..=b`)
/// or exclusive (`a..b`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    /// The smallest value allowed, or none.
    pub start: Option<Limit>,
    /// The end, or none.
    pub end: Option<Limit>,
    /// Whether `end` itself is allowed.
    pub end_inclusive: bool,
}

impl Range {
    /// Whether the integer `value` is in the range.
    pub fn contains_integer(&self, value: i128) -> bool {
        let above = match self.start {
            None => true,
            Some(Limit::Integer(start)) => value >= start,
            Some(Limit::Float(start)) => value as f64 >= start,
        };
        let below = match self.end {
            None => true,
            Some(Limit::Integer(end)) if self.end_inclusive => value <= end,
            Some(Limit::Integer(end)) => value < end,
            Some(Limit::Float(end)) if self.end_inclusive => value as f64 <= end,
            Some(Limit::Float(end)) => (value as f64) < end,
        };
        above && below
    }

    /// Whether the float `value` is in the range. NaN is in no range with a
    /// limit.
    pub fn contains_float(&self, value: f64) -> bool {
        let above = self.start.is_none_or(|start| value >= start.as_f64());
        let below = self.end.is_none_or(|end| {
            if self.end_inclusive {
                value <= end.as_f64()
            } else {
                value < end.as_f64()
            }
        });
        above && below
    }
}

impl fmt::Display for Range {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(start) = self.start {
            write!(f, "{start}")?;
        }
        write!(f, "..")?;
        if let Some(end) = self.end {
            if self.end_inclusive {
                write!(f, "=")?;
            }
            write!(f, "{end}")?;
        }
        Ok(())
    }
}

/// The checks a field's attributes add to its value: what
/// [`ParamField::check_field`](crate::ParamField::check_field) is given. The
/// default checks no range and refuses a non-finite float.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Constraints {
    /// The range each number of the value must be in.
    pub range: Option<Range>,
    /// Whether a float may be infinite or NaN.
    pub allow_non_finite: bool,
}
