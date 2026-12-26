// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The values of a finished op run, kept with the version the run made: the
//! values that describe the whole run, and the ones with an entry per point
//! apart from them, so that a reply can carry the first and give only the
//! count of the second. Which is which is the values schema's to say
//! ([`FieldType::PerPoint`]).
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
    /// The values, with `{ "count": n }` in the place of each value per point.
    summary: Value,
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
        let mut per_point = Vec::new();
        let summary = summarised(
            &FieldType::Struct(schema),
            values,
            &ParamPath::root(),
            &mut per_point,
        );
        Self {
            op,
            summary,
            per_point: Some(per_point),
        }
    }

    /// The values that are not per point, and the count of entries of each
    /// that is.
    pub(crate) fn summary(&self) -> &Value {
        &self.summary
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
    /// version's reconstruction. The summary stays.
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

/// `value`, of `field_type`, with each value per point in it replaced by its
/// count and added to `per_point` under its path.
fn summarised(
    field_type: &FieldType,
    value: Value,
    path: &ParamPath,
    per_point: &mut Vec<PerPointRecords>,
) -> Value {
    match (field_type, value) {
        (FieldType::PerPoint(_), Value::Array(entries)) => {
            let count = entries.len();
            per_point.push(PerPointRecords::new(path.to_string(), entries));
            json!({ "count": count })
        }
        (FieldType::Struct(schema), Value::Object(fields)) => {
            summarised_fields(schema, fields, path, per_point)
        }
        (FieldType::TaggedVariant { variants }, Value::Object(fields)) => {
            let kind = fields.get("kind").and_then(Value::as_str);
            match variants.iter().find(|variant| kind == Some(variant.name)) {
                Some(variant) => summarised_fields(&variant.fields, fields, path, per_point),
                None => Value::Object(fields),
            }
        }
        (FieldType::Optional(item), value) => summarised(item, value, path, per_point),
        (FieldType::List(item), Value::Array(elements)) => (elements.into_iter().enumerate())
            .map(|(i, element)| summarised(item, element, &path.index(i), per_point))
            .collect(),
        (_, value) => value,
    }
}

/// [`summarised`] of each field of a struct or of a variant.
fn summarised_fields(
    schema: &Schema,
    fields: Map<String, Value>,
    path: &ParamPath,
    per_point: &mut Vec<PerPointRecords>,
) -> Value {
    let fields = fields.into_iter().map(|(key, value)| {
        let value = match schema.field(&key) {
            Some(field) => summarised(&field.field_type, value, &path.key(&key), per_point),
            None => value,
        };
        (key, value)
    });
    Value::Object(fields.collect())
}
