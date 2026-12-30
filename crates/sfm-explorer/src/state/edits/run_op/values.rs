// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The values of a finished op run, kept with the version the run made: the
//! values that describe the whole run, and apart from them the ones with an
//! entry per point and the long lists, so that a reply can carry the first and
//! give only the count of the others. Which is which is the values schema's to
//! say: a value per point is a [`FieldType::PerPoint`], and a long list is a
//! [`FieldType::List`] whose field is `advanced`.
//!
//! See `specs/ops.md` § "The values of a run".

use sfmtool_ops::DynOp;
use sfmtool_params::serde_json::{json, Map, Value};
use sfmtool_params::{FieldType, ParamPath, Schema};

#[cfg(test)]
mod tests;

/// What the op run that made a version reported.
pub(crate) struct OpRun {
    /// The op that ran.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    pub(crate) op: &'static dyn DynOp,
    /// The values, with `{ "count": n }` in the place of each value per point
    /// and each long list.
    summary: Value,
    /// Each long list by its path, as JSON text. The history's budget neither
    /// counts nor releases one: it has far fewer entries than there are points.
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    lists: Vec<(String, String)>,
    /// The values per point, or `None` once the history's budget has released
    /// the version.
    per_point: Option<Vec<PerPointRecords>>,
}

impl OpRun {
    /// The run of `op` that reported `values`, as
    /// [`DynRun::values`](sfmtool_ops::DynRun::values) holds them.
    pub(crate) fn new(op: &'static dyn DynOp, values: Value) -> Self {
        Self::of_schema(op, op.values_schema(), values)
    }

    fn of_schema(op: &'static dyn DynOp, schema: Schema, values: Value) -> Self {
        let mut apart = Apart::default();
        let summary = summarised(
            &FieldType::Struct(schema),
            values,
            &ParamPath::root(),
            &mut apart,
        );
        Self {
            op,
            summary,
            lists: apart.lists,
            per_point: Some(apart.per_point),
        }
    }

    /// The values that are neither per point nor a long list, and the count of
    /// entries of each that is.
    pub(crate) fn summary(&self) -> &Value {
        &self.summary
    }

    /// The entries of the long list at `path`, a value's name, or a dotted path
    /// where it is inside a group; `None` where the run reported no such list.
    #[cfg(any(test, feature = "mcp"))]
    pub(crate) fn list(&self, path: &str) -> Option<Vec<Value>> {
        let (_, text) = self.lists.iter().find(|(at, _)| at == path)?;
        sfmtool_params::serde_json::from_str(text).ok()
    }

    /// What the point at `index` in the version the run made has in each value
    /// per point: the value's name, a dotted path where it is inside a group,
    /// with the point's record there, or null where it has none. `None` once
    /// the records are released.
    #[cfg(any(test, feature = "mcp"))]
    pub(crate) fn records_of(&self, index: u32) -> Option<Map<String, Value>> {
        let records = self.per_point.as_ref()?.iter();
        Some(
            records
                .map(|value| (value.path.clone(), value.of(index).unwrap_or(Value::Null)))
                .collect(),
        )
    }

    /// The bytes the records per point hold, as the history's budget counts
    /// them.
    pub(crate) fn bytes(&self) -> u64 {
        let values = self.per_point.iter().flatten();
        values.map(PerPointRecords::bytes).sum()
    }

    /// Drop the records per point, as the history's budget releases the
    /// version's reconstruction. The summary and the long lists stay.
    pub(crate) fn release(&mut self) {
        self.per_point = None;
    }
}

/// One value per point. The records are held as JSON text in one string, since
/// a tree of JSON values takes several times the memory, for every point.
struct PerPointRecords {
    #[cfg_attr(not(feature = "mcp"), allow(dead_code))]
    path: String,
    /// The points' indexes, ascending.
    indexes: Vec<u32>,
    /// Where each point's record ends in `text`.
    ends: Vec<usize>,
    text: String,
}

impl PerPointRecords {
    /// The entries of a value per point: objects with the point's `index` and
    /// its record's fields, in the order of the indexes.
    fn new(path: String, entries: Vec<Value>) -> Self {
        let mut records = Self {
            path,
            indexes: Vec::with_capacity(entries.len()),
            ends: Vec::with_capacity(entries.len()),
            text: String::new(),
        };
        for entry in entries {
            let index = entry["index"].as_u64().and_then(|i| u32::try_from(i).ok());
            let (Some(index), Value::Object(fields)) = (index, entry) else {
                continue;
            };
            let record: Map<String, Value> = (fields.into_iter())
                .filter(|(key, _)| key != "index")
                .collect();
            records.indexes.push(index);
            records.text.push_str(&Value::Object(record).to_string());
            records.ends.push(records.text.len());
        }
        records.text.shrink_to_fit();
        records
    }

    #[cfg(any(test, feature = "mcp"))]
    fn of(&self, index: u32) -> Option<Value> {
        let at = self.indexes.binary_search(&index).ok()?;
        let start = at.checked_sub(1).map_or(0, |before| self.ends[before]);
        sfmtool_params::serde_json::from_str(&self.text[start..self.ends[at]]).ok()
    }

    fn bytes(&self) -> u64 {
        (std::mem::size_of_val(self.indexes.as_slice())
            + std::mem::size_of_val(self.ends.as_slice())
            + self.text.len()) as u64
    }
}

/// What [`summarised`] takes out of a run's values, each under its path.
#[derive(Default)]
struct Apart {
    per_point: Vec<PerPointRecords>,
    lists: Vec<(String, String)>,
}

/// `value`, of `field_type`, with each value per point and each long list in it
/// replaced by its count and added to `apart`.
fn summarised(field_type: &FieldType, value: Value, path: &ParamPath, apart: &mut Apart) -> Value {
    match (field_type, value) {
        (FieldType::PerPoint(_), Value::Array(entries)) => {
            let count = entries.len();
            let records = PerPointRecords::new(path.to_string(), entries);
            apart.per_point.push(records);
            json!({ "count": count })
        }
        (FieldType::Struct(schema), Value::Object(fields)) => {
            summarised_fields(schema, fields, path, apart)
        }
        (FieldType::TaggedVariant { variants }, Value::Object(fields)) => {
            let kind = fields.get("kind").and_then(Value::as_str);
            match variants.iter().find(|variant| kind == Some(variant.name)) {
                Some(variant) => summarised_fields(&variant.fields, fields, path, apart),
                None => Value::Object(fields),
            }
        }
        (FieldType::Optional(item), value) => summarised(item, value, path, apart),
        (FieldType::List(item), Value::Array(elements)) => (elements.into_iter().enumerate())
            .map(|(i, element)| summarised(item, element, &path.index(i), apart))
            .collect(),
        (_, value) => value,
    }
}

/// [`summarised`] of each field of a struct or of a variant.
fn summarised_fields(
    schema: &Schema,
    fields: Map<String, Value>,
    path: &ParamPath,
    apart: &mut Apart,
) -> Value {
    let fields = fields.into_iter().map(|(key, value)| {
        let value = match (schema.field(&key), value) {
            (Some(field), Value::Array(entries))
                if field.advanced && matches!(field.field_type, FieldType::List(_)) =>
            {
                let count = entries.len();
                let text = Value::Array(entries).to_string();
                apart.lists.push((path.key(&key).to_string(), text));
                json!({ "count": count })
            }
            (Some(field), value) => summarised(&field.field_type, value, &path.key(&key), apart),
            (None, value) => value,
        };
        (key, value)
    });
    Value::Object(fields.collect())
}
