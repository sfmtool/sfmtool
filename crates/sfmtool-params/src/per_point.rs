// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A value with one entry per point of a reconstruction.

use serde_json::Value;

use crate::field::ValueField;
use crate::schema::{Field, FieldType, Schema};

/// A value with one entry per point of the reconstruction a run returns, each
/// under the point's index there: what a report holds per point.
///
/// The indexes are those of the reconstruction the run returns, which for a
/// run that changed nothing is its input as it was given. They ascend, and
/// they have gaps where that reconstruction has pending point edits, whose
/// deleted and replaced points keep an index that names no point. So the
/// entries carry their indexes and are not read by position.
///
/// It is the field type [`FieldType::PerPoint`], by which a surface tells it
/// from the values that describe the whole run. On the wire it is a list with
/// one object per point, in the order of the indexes: `index`, then the
/// fields of `T` where it is a struct, or else `value`. A struct whose field has
/// another name than `index` is an entry:
///
/// ```
/// use sfmtool_params::{PerPoint, Values};
/// #[derive(Values)]
/// struct Turn {
///     round: u32,
/// }
/// PerPoint::of_every_point(vec![Turn { round: 0 }]).to_field_value();
/// # use sfmtool_params::ValueField;
/// ```
///
/// A struct with a field `index` of its own does not compile there:
///
/// ```compile_fail
/// use sfmtool_params::{PerPoint, Values};
/// #[derive(Values)]
/// struct Turn {
///     index: u32,
/// }
/// PerPoint::of_every_point(vec![Turn { index: 0 }]).to_field_value();
/// # use sfmtool_params::ValueField;
/// ```
///
/// # Example
///
/// ```
/// use sfmtool_params::{serde_json::json, PerPoint, ValueField};
///
/// let turn_deg = PerPoint::of_every_point(vec![1.5, 0.0]);
/// assert_eq!(turn_deg.get(0), Some(&1.5));
/// assert_eq!(
///     turn_deg.to_field_value(),
///     json!([{ "index": 0, "value": 1.5 }, { "index": 1, "value": 0.0 }])
/// );
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PerPoint<T> {
    /// Ascending by index, no index twice.
    entries: Vec<(u32, T)>,
}

impl<T> Default for PerPoint<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

impl<T> PerPoint<T> {
    /// The value of a reconstruction with no pending point edit, whose points
    /// are numbered without gaps: `entries[i]` is the entry of point `i`.
    pub fn of_every_point(entries: Vec<T>) -> Self {
        let indexed = entries.into_iter().enumerate();
        Self {
            entries: indexed.map(|(i, entry)| (i as u32, entry)).collect(),
        }
    }

    /// The same entries under the indexes `new_index` gives their points, in
    /// the order of those. An entry whose point has no index there is left
    /// out, and of two points given one index only the first is kept.
    pub fn renumbered(self, new_index: impl Fn(u32) -> Option<u32>) -> Self {
        let mut entries: Vec<(u32, T)> = (self.entries.into_iter())
            .filter_map(|(index, entry)| Some((new_index(index)?, entry)))
            .collect();
        entries.sort_by_key(|(index, _)| *index);
        entries.dedup_by_key(|(index, _)| *index);
        Self { entries }
    }

    /// The entry of the point at `index`, or `None` where no point is.
    pub fn get(&self, index: u32) -> Option<&T> {
        let at = self.entries.binary_search_by_key(&index, |(i, _)| *i);
        at.ok().map(|k| &self.entries[k].1)
    }

    /// Each point's index with its entry, ascending.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (u32, &T)> {
        self.entries.iter().map(|(index, entry)| (*index, entry))
    }

    /// How many points have an entry.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no point has one.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl<T: ValueField> PerPoint<T> {
    /// Refuses, when compiled, an entry whose own `index` would overwrite the
    /// point's.
    const ENTRY_HAS_NO_INDEX: () = assert!(
        !T::HAS_INDEX_FIELD,
        "the entries of a `PerPoint` have a field named `index`, which would overwrite the \
         index of the point"
    );
}

impl<T: ValueField> ValueField for PerPoint<T> {
    fn field_type() -> FieldType {
        let () = Self::ENTRY_HAS_NO_INDEX;
        FieldType::PerPoint(Box::new(T::field_type()))
    }

    fn to_field_value(&self) -> Value {
        let () = Self::ENTRY_HAS_NO_INDEX;
        let entries = self.entries.iter().map(|(index, entry)| {
            let mut map = serde_json::Map::new();
            map.insert("index".to_owned(), Value::from(*index));
            match entry.to_field_value() {
                Value::Object(fields) if T::IS_STRUCT => map.extend(fields),
                other => {
                    map.insert("value".to_owned(), other);
                }
            }
            Value::Object(map)
        });
        Value::Array(entries.collect())
    }
}

/// The fields of one entry on the wire, for entries of the field type `item`:
/// `index`, then the fields of a struct, or else `value`.
fn entry_schema(item: &FieldType) -> Schema {
    let index = Field {
        doc: "The index of the point in the reconstruction the run returned.",
        allow_non_finite: false,
        ..value_field("index", "Index", u32::field_type())
    };
    let mut fields = vec![index];
    fields.extend(struct_or_value(item.clone()).fields);
    Schema { fields }
}

/// The list an entry field type `item` is on the wire.
pub(crate) fn as_list(item: &FieldType) -> FieldType {
    FieldType::List(Box::new(FieldType::Struct(entry_schema(item))))
}

/// The fields of a struct, or the one field `value` where `field_type` is not
/// a struct.
pub(crate) fn struct_or_value(field_type: FieldType) -> Schema {
    match field_type {
        FieldType::Struct(schema) => schema,
        other => Schema {
            fields: vec![value_field("value", "Value", other)],
        },
    }
}

/// A field of a values schema with no doc.
fn value_field(name: &'static str, label: &'static str, field_type: FieldType) -> Field {
    Field {
        name,
        label,
        doc: "",
        field_type,
        default: Value::Null,
        unit: None,
        quantity: None,
        range: None,
        allow_non_finite: true,
        log_scale: false,
        advanced: false,
        show_if: None,
    }
}
