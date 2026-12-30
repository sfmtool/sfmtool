// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A value with one entry per element of the object a run returns: per point,
//! per image or per camera of a reconstruction.

use std::marker::PhantomData;

use serde_json::Value;

use crate::element::{Camera, Element, ElementType, Image, Point};
use crate::field::ValueField;
use crate::schema::{Field, FieldType, Schema};

/// A value with one entry per point of the reconstruction a run returns.
pub type PerPoint<T> = PerElement<Point, T>;

/// A value with one entry per image of the reconstruction a run returns.
pub type PerImage<T> = PerElement<Image, T>;

/// A value with one entry per camera of the reconstruction a run returns.
pub type PerCamera<T> = PerElement<Camera, T>;

/// A value with one entry per element of the reconstruction a run returns,
/// each under the element's index there: what a report holds per point
/// ([`PerPoint`]), per image ([`PerImage`]) or per camera ([`PerCamera`]). `E`
/// names the [`ElementType`].
///
/// That reconstruction has no pending edits, so its elements are numbered
/// from 0 without gaps, and there is an entry for each. An input with pending
/// edits can number the same points otherwise, so on the wire an entry says
/// which index is its element's.
///
/// It is the field type [`FieldType::PerElement`], by which a surface tells it
/// from the values that describe the whole run. On the wire it is a list with
/// one object per element, in the order of the indexes: `index`, then the
/// fields of `T` where it is a struct, or else `value`. A struct whose field has
/// another name than `index` is an entry:
///
/// ```
/// use sfmtool_params::{PerPoint, Values};
/// #[derive(Values)]
/// struct Turn {
///     round: u32,
/// }
/// PerPoint::of_every_element(vec![Turn { round: 0 }]).to_field_value();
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
/// PerPoint::of_every_element(vec![Turn { index: 0 }]).to_field_value();
/// # use sfmtool_params::ValueField;
/// ```
///
/// # Example
///
/// ```
/// use sfmtool_params::{serde_json::json, PerImage, ValueField};
///
/// let exposure_stops = PerImage::of_every_element(vec![1.5, 0.0]);
/// assert_eq!(exposure_stops.get(0), Some(&1.5));
/// assert_eq!(
///     exposure_stops.to_field_value(),
///     json!([{ "index": 0, "value": 1.5 }, { "index": 1, "value": 0.0 }])
/// );
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PerElement<E, T> {
    /// `entries[i]` is the entry of element `i`.
    entries: Vec<T>,
    element: PhantomData<E>,
}

impl<E, T> Default for PerElement<E, T> {
    fn default() -> Self {
        Self::of_every_element(Vec::new())
    }
}

impl<E, T> PerElement<E, T> {
    /// The value whose entry of element `i` is `entries[i]`.
    pub fn of_every_element(entries: Vec<T>) -> Self {
        Self {
            entries,
            element: PhantomData,
        }
    }

    /// The entry of the element at `index`, or `None` past the last element.
    pub fn get(&self, index: u32) -> Option<&T> {
        self.entries.get(index as usize)
    }

    /// Each element's index with its entry, ascending.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (u32, &T)> {
        let entries = self.entries.iter().enumerate();
        entries.map(|(index, entry)| (index as u32, entry))
    }

    /// How many elements have an entry.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no element has one.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl<E, T: ValueField> PerElement<E, T> {
    /// Refuses, when compiled, an entry whose own `index` would overwrite the
    /// element's.
    const ENTRY_HAS_NO_INDEX: () = assert!(
        !T::HAS_INDEX_FIELD,
        "the entries of a value per element have a field named `index`, which would overwrite \
         the index of the element"
    );
}

impl<E: Element, T: ValueField> ValueField for PerElement<E, T> {
    fn field_type() -> FieldType {
        let () = Self::ENTRY_HAS_NO_INDEX;
        FieldType::PerElement {
            element: E::TYPE,
            item: Box::new(T::field_type()),
        }
    }

    fn to_field_value(&self) -> Value {
        let () = Self::ENTRY_HAS_NO_INDEX;
        let entries = self.iter().map(|(index, entry)| {
            let mut map = serde_json::Map::new();
            map.insert("index".to_owned(), Value::from(index));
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

/// The fields of one entry on the wire, for entries of the field type `item`
/// keyed by `element`: `index`, then the fields of a struct, or else `value`.
fn entry_schema(element: ElementType, item: &FieldType) -> Schema {
    let index = Field {
        doc: element.index_doc(),
        allow_non_finite: false,
        ..value_field("index", "Index", u32::field_type())
    };
    let mut fields = vec![index];
    fields.extend(struct_or_value(item.clone()).fields);
    Schema { fields }
}

/// The list that a value per `element`, with entries of the field type `item`,
/// is on the wire.
pub(crate) fn as_list(element: ElementType, item: &FieldType) -> FieldType {
    FieldType::List(Box::new(FieldType::Struct(entry_schema(element, item))))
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
