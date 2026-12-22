// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Shorter forms of a JSON Schema, for a caller that sends it to every client:
//! its repeated parts written once, and its descriptions cut or left out.

use std::collections::HashMap;

use serde_json::{json, Map, Value};

use crate::doc_text::first_sentence;

/// `schema` with each `description` cut to its first sentence, its rustdoc
/// links written as their text.
pub fn brief_descriptions(schema: &Value) -> Value {
    with_descriptions(schema, &|doc| Some(first_sentence(doc)))
}

/// `schema` with no `description`.
pub fn without_descriptions(schema: &Value) -> Value {
    with_descriptions(schema, &|_| None)
}

/// `schema` with each `description` replaced by what `edit` makes of it. The
/// keys of `properties` are names of settings, so one called `description` is
/// kept.
fn with_descriptions(schema: &Value, edit: &dyn Fn(&str) -> Option<String>) -> Value {
    let Some(map) = schema.as_object() else {
        return schema.clone();
    };
    let mut out = Map::new();
    for (keyword, value) in map {
        let value = match (keyword.as_str(), value) {
            ("description", Value::String(doc)) => match edit(doc) {
                Some(doc) => Value::String(doc),
                None => continue,
            },
            ("properties" | "$defs", Value::Object(entries)) => Value::Object(
                entries
                    .iter()
                    .map(|(name, entry)| (name.clone(), with_descriptions(entry, edit)))
                    .collect(),
            ),
            ("oneOf", Value::Array(items)) => {
                Value::Array(items.iter().map(|i| with_descriptions(i, edit)).collect())
            }
            ("items", items) => with_descriptions(items, edit),
            _ => value.clone(),
        };
        out.insert(keyword.clone(), value);
    }
    Value::Object(out)
}

/// `schema`, a JSON Schema of an object, with each large property schema that
/// occurs more than once written once under `$defs` and named by `$ref`
/// where it occurs.
///
/// Settings structs share their parts: a fit's options are in every step that
/// ends with a fit, so the schema of a choice between the steps repeats them
/// for each step. A property keeps its own `description` and `default` beside
/// its `$ref`, which draft 2020-12 allows, so nothing is left out. A
/// definition is named after the property it was first found under, with a
/// number where two differ. An existing `$defs` of `schema` is replaced.
pub fn share_repeated_schemas(schema: &Value) -> Value {
    let mut sharing = Sharing::default();
    sharing.find(schema);
    let mut shared = sharing.share(schema);
    if let (Value::Object(root), false) = (&mut shared, sharing.defs.is_empty()) {
        root.insert("$defs".into(), Value::Object(sharing.defs));
    }
    shared
}

/// The shortest schema, in bytes, worth a definition: a reference costs about
/// thirty.
const MIN_SHARED_BYTES: usize = 120;

#[derive(Default)]
struct Sharing {
    /// How often each property schema occurs, less its description and
    /// default, and the property names it occurs under, by its text.
    found: HashMap<String, (usize, Vec<String>)>,
    /// The name each definition has been given, by its schema's text.
    names: HashMap<String, String>,
    defs: Map<String, Value>,
}

/// A property's schema without the keywords that belong to the property, or
/// `None` where it is neither an object with fields nor a choice of them.
fn shared_body(property: &Value) -> Option<Value> {
    let map = property.as_object()?;
    if !map.contains_key("properties") && !map.contains_key("oneOf") {
        return None;
    }
    let body = map
        .iter()
        .filter(|(keyword, _)| !["description", "default"].contains(&keyword.as_str()))
        .map(|(keyword, value)| (keyword.clone(), value.clone()))
        .collect();
    Some(Value::Object(body))
}

impl Sharing {
    fn find(&mut self, schema: &Value) {
        if let Some(Value::Object(properties)) = schema.get("properties") {
            for (name, property) in properties {
                if let Some(body) = shared_body(property) {
                    let (count, names) = self.found.entry(body.to_string()).or_default();
                    *count += 1;
                    names.push(name.clone());
                }
                self.find(property);
            }
        }
        if let Some(Value::Array(items)) = schema.get("oneOf") {
            items.iter().for_each(|item| self.find(item));
        }
        if let Some(items) = schema.get("items") {
            self.find(items);
        }
    }

    fn share(&mut self, schema: &Value) -> Value {
        let Some(map) = schema.as_object() else {
            return schema.clone();
        };
        let mut out = Map::new();
        for (keyword, value) in map {
            let value = match (keyword.as_str(), value) {
                ("properties", Value::Object(properties)) => Value::Object(
                    properties
                        .iter()
                        .map(|(name, property)| (name.clone(), self.share_property(property)))
                        .collect(),
                ),
                ("oneOf", Value::Array(items)) => {
                    Value::Array(items.iter().map(|item| self.share(item)).collect())
                }
                ("items", items) => self.share(items),
                _ => value.clone(),
            };
            out.insert(keyword.clone(), value);
        }
        Value::Object(out)
    }

    fn share_property(&mut self, property: &Value) -> Value {
        let Some(body) = shared_body(property) else {
            return self.share(property);
        };
        let text = body.to_string();
        let occurs = self.found.get(&text).map_or(0, |(count, _)| *count);
        if occurs < 2 || text.len() < MIN_SHARED_BYTES {
            return self.share(property);
        }
        let name = match self.names.get(&text) {
            Some(name) => name.clone(),
            None => self.define(text, &body),
        };
        let mut out = Map::new();
        out.insert("$ref".into(), json!(format!("#/$defs/{name}")));
        for keyword in ["description", "default"] {
            if let Some(value) = property.get(keyword) {
                out.insert(keyword.into(), value.clone());
            }
        }
        Value::Object(out)
    }

    /// Adds the definition of `body`, whose text is `text`, and gives its
    /// name.
    fn define(&mut self, text: String, body: &Value) -> String {
        // An op choice's `params` says less than the name of a struct's field
        // that holds the same settings.
        let base = self
            .found
            .get(&text)
            .and_then(|(_, under)| under.iter().find(|name| *name != "params"))
            .map_or("params", String::as_str)
            .to_owned();
        let mut name = base.clone();
        let mut n = 1;
        while self.defs.contains_key(&name) {
            n += 1;
            name = format!("{base}_{n}");
        }
        self.names.insert(text, name.clone());
        // The name is taken before the parts inside take theirs.
        self.defs.insert(name.clone(), Value::Null);
        let shared = self.share(body);
        self.defs.insert(name.clone(), shared);
        name
    }
}
