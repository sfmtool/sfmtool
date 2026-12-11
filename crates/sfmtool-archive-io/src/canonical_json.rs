// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The one spelling of JSON that sfmtool stores or hashes: compact, with the
//! keys of every map sorted and the fields of every struct in declaration
//! order, whatever order the map holds its keys in.
//!
//! `serde_json` writes a map's keys in the map's own order. A
//! `serde_json::Value` object is a `BTreeMap`, and so sorted, unless some crate
//! in the build enables `serde_json`'s `preserve_order` feature, which Cargo
//! then turns on for every crate and which makes it an insertion-ordered map.
//! [`canonical_json_bytes`] writes the same bytes in both builds: it sorts each
//! map's entries by key, as a `BTreeMap<String, _>` orders them (by the
//! key's UTF-8 bytes), and leaves a struct's fields, which `serde` hands over
//! through `serialize_struct` rather than `serialize_map`, in the order the
//! struct declares them. That is what `serde_json::to_vec` writes in a build
//! without `preserve_order` for every value whose maps are `Value` objects or
//! `BTreeMap<String, _>`, which is every map a format stores.

use serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant, Serializer,
};
use serde_json::value::RawValue;

/// `value` as compact JSON with the keys of every map sorted and the fields
/// of every struct in declaration order: the bytes a JSON entry stores and a
/// section hash is taken over, and what any other JSON sfmtool keeps on disk
/// is written as.
///
/// A map's keys are compared as strings by their UTF-8 bytes, the order of a
/// `BTreeMap<String, _>`; an integer or `bool` key is compared as the string
/// `serde_json` writes for it. A struct with a `#[serde(flatten)]` field is
/// handed to the serializer as a map, so its keys are sorted too.
///
/// # Example
///
/// ```
/// let mut object = serde_json::Map::new();
/// object.insert("zeta".to_string(), 1.into());
/// object.insert("alpha".to_string(), 2.into());
/// let bytes = sfmtool_archive_io::canonical_json_bytes(&object).unwrap();
/// assert_eq!(bytes, br#"{"alpha":2,"zeta":1}"#);
/// ```
pub fn canonical_json_bytes<T: Serialize + ?Sized>(value: &T) -> serde_json::Result<Vec<u8>> {
    serde_json::to_vec(&Canonical(value))
}

/// `value` serialized through [`SortingSerializer`], so that every value
/// nested in it is too.
struct Canonical<'a, T: ?Sized>(&'a T);

impl<T: Serialize + ?Sized> Serialize for Canonical<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(SortingSerializer(serializer))
    }
}

/// A serializer that hands every call to the one it wraps, except that a map
/// is collected and handed over with its entries sorted by key.
struct SortingSerializer<S>(S);

/// A sequence, tuple or struct of the wrapped serializer, whose elements and
/// fields are serialized through [`Canonical`].
struct Forward<C>(C);

/// A map's entries, each value already written as canonical JSON, handed to
/// the wrapped serializer sorted by key when the map ends.
struct SortedMap<S> {
    serializer: S,
    entries: Vec<(String, Box<RawValue>)>,
    key: Option<String>,
}

/// The string `serde_json` writes for an object key.
fn key_string<K: Serialize + ?Sized>(key: &K) -> serde_json::Result<String> {
    use serde_json::Value;
    match serde_json::to_value(key)? {
        Value::String(text) => Ok(text),
        // `serde_json` writes an integer or `bool` key as its JSON text,
        // quoted.
        Value::Number(number) => Ok(number.to_string()),
        Value::Bool(flag) => Ok(flag.to_string()),
        _ => Err(ser::Error::custom("a JSON object key must be a string")),
    }
}

macro_rules! forward_scalars {
    ($($method:ident($type:ty)),* $(,)?) => {
        $(
            fn $method(self, v: $type) -> Result<S::Ok, S::Error> {
                self.0.$method(v)
            }
        )*
    };
}

impl<S: Serializer> Serializer for SortingSerializer<S> {
    type Ok = S::Ok;
    type Error = S::Error;
    type SerializeSeq = Forward<S::SerializeSeq>;
    type SerializeTuple = Forward<S::SerializeTuple>;
    type SerializeTupleStruct = Forward<S::SerializeTupleStruct>;
    type SerializeTupleVariant = Forward<S::SerializeTupleVariant>;
    type SerializeMap = SortedMap<S>;
    type SerializeStruct = Forward<S::SerializeStruct>;
    type SerializeStructVariant = Forward<S::SerializeStructVariant>;

    forward_scalars!(
        serialize_bool(bool),
        serialize_i8(i8),
        serialize_i16(i16),
        serialize_i32(i32),
        serialize_i64(i64),
        serialize_i128(i128),
        serialize_u8(u8),
        serialize_u16(u16),
        serialize_u32(u32),
        serialize_u64(u64),
        serialize_u128(u128),
        serialize_f32(f32),
        serialize_f64(f64),
        serialize_char(char),
        serialize_str(&str),
        serialize_bytes(&[u8]),
        serialize_unit_struct(&'static str),
    );

    fn serialize_none(self) -> Result<S::Ok, S::Error> {
        self.0.serialize_none()
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<S::Ok, S::Error> {
        self.0.serialize_some(&Canonical(value))
    }

    fn serialize_unit(self) -> Result<S::Ok, S::Error> {
        self.0.serialize_unit()
    }

    fn serialize_unit_variant(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
    ) -> Result<S::Ok, S::Error> {
        self.0.serialize_unit_variant(name, variant_index, variant)
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<S::Ok, S::Error> {
        self.0.serialize_newtype_struct(name, &Canonical(value))
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<S::Ok, S::Error> {
        self.0
            .serialize_newtype_variant(name, variant_index, variant, &Canonical(value))
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, S::Error> {
        Ok(Forward(self.0.serialize_seq(len)?))
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, S::Error> {
        Ok(Forward(self.0.serialize_tuple(len)?))
    }

    fn serialize_tuple_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, S::Error> {
        Ok(Forward(self.0.serialize_tuple_struct(name, len)?))
    }

    fn serialize_tuple_variant(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, S::Error> {
        Ok(Forward(self.0.serialize_tuple_variant(
            name,
            variant_index,
            variant,
            len,
        )?))
    }

    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, S::Error> {
        Ok(SortedMap {
            serializer: self.0,
            entries: Vec::with_capacity(len.unwrap_or(0)),
            key: None,
        })
    }

    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, S::Error> {
        Ok(Forward(self.0.serialize_struct(name, len)?))
    }

    fn serialize_struct_variant(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStructVariant, S::Error> {
        Ok(Forward(self.0.serialize_struct_variant(
            name,
            variant_index,
            variant,
            len,
        )?))
    }

    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

impl<C: SerializeSeq> SerializeSeq for Forward<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), C::Error> {
        self.0.serialize_element(&Canonical(value))
    }

    fn end(self) -> Result<C::Ok, C::Error> {
        self.0.end()
    }
}

impl<C: SerializeTuple> SerializeTuple for Forward<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), C::Error> {
        self.0.serialize_element(&Canonical(value))
    }

    fn end(self) -> Result<C::Ok, C::Error> {
        self.0.end()
    }
}

impl<C: SerializeTupleStruct> SerializeTupleStruct for Forward<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), C::Error> {
        self.0.serialize_field(&Canonical(value))
    }

    fn end(self) -> Result<C::Ok, C::Error> {
        self.0.end()
    }
}

impl<C: SerializeTupleVariant> SerializeTupleVariant for Forward<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), C::Error> {
        self.0.serialize_field(&Canonical(value))
    }

    fn end(self) -> Result<C::Ok, C::Error> {
        self.0.end()
    }
}

impl<C: SerializeStruct> SerializeStruct for Forward<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), C::Error> {
        self.0.serialize_field(key, &Canonical(value))
    }

    fn skip_field(&mut self, key: &'static str) -> Result<(), C::Error> {
        self.0.skip_field(key)
    }

    fn end(self) -> Result<C::Ok, C::Error> {
        self.0.end()
    }
}

impl<C: SerializeStructVariant> SerializeStructVariant for Forward<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), C::Error> {
        self.0.serialize_field(key, &Canonical(value))
    }

    fn skip_field(&mut self, key: &'static str) -> Result<(), C::Error> {
        self.0.skip_field(key)
    }

    fn end(self) -> Result<C::Ok, C::Error> {
        self.0.end()
    }
}

impl<S: Serializer> SerializeMap for SortedMap<S> {
    type Ok = S::Ok;
    type Error = S::Error;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), S::Error> {
        self.key = Some(key_string(key).map_err(ser::Error::custom)?);
        Ok(())
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), S::Error> {
        let key = self
            .key
            .take()
            .ok_or_else(|| ser::Error::custom("a map value was given before its key"))?;
        // The value's own canonical JSON, kept until the map ends: a value
        // cannot be handed over before every key is known, and the borrow of
        // it does not outlast this call.
        let json = serde_json::to_string(&Canonical(value))
            .and_then(RawValue::from_string)
            .map_err(ser::Error::custom)?;
        self.entries.push((key, json));
        Ok(())
    }

    fn end(self) -> Result<S::Ok, S::Error> {
        let mut entries = self.entries;
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let mut map = self.serializer.serialize_map(Some(entries.len()))?;
        for (key, value) in &entries {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}
