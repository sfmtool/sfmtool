// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What was wrong with a settings value, and where in it.

use std::fmt;

use serde_json::Value;

use crate::schema::Range;

/// One step of a [`ParamPath`]: a key of an object or an index of a list.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PathSegment {
    /// A key of an object, as the JSON value spells it.
    Key(String),
    /// An index of a list, from 0.
    Index(usize),
}

/// Where a field is in a settings value, written `fit.localize.sampler` or
/// `points[3].radius`. The root, the whole value, has no segments.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ParamPath {
    segments: Vec<PathSegment>,
}

impl ParamPath {
    /// The path of the whole value.
    pub fn root() -> Self {
        Self::default()
    }

    /// This path followed by the object key `key`.
    pub fn key(&self, key: &str) -> Self {
        let mut segments = self.segments.clone();
        segments.push(PathSegment::Key(key.to_owned()));
        Self { segments }
    }

    /// This path followed by the list index `index`.
    pub fn index(&self, index: usize) -> Self {
        let mut segments = self.segments.clone();
        segments.push(PathSegment::Index(index));
        Self { segments }
    }

    /// This path followed by the steps of `path`.
    pub fn join(&self, path: &ParamPath) -> Self {
        let mut segments = self.segments.clone();
        segments.extend_from_slice(&path.segments);
        Self { segments }
    }

    /// The steps from the root, in order.
    pub fn segments(&self) -> &[PathSegment] {
        &self.segments
    }

    /// Whether this is the path of the whole value.
    pub fn is_root(&self) -> bool {
        self.segments.is_empty()
    }
}

impl fmt::Display for ParamPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, segment) in self.segments.iter().enumerate() {
            match segment {
                PathSegment::Key(key) if i == 0 => write!(f, "{key}")?,
                PathSegment::Key(key) => write!(f, ".{key}")?,
                PathSegment::Index(index) => write!(f, "[{index}]")?,
            }
        }
        Ok(())
    }
}

/// What was wrong, without where; [`ParamsError`] adds the path.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ParamsErrorKind {
    /// The path's last key is not a field of the object it is in.
    UnknownKey {
        /// The keys the object takes, in schema order.
        known: Vec<&'static str>,
    },
    /// The JSON value is of a type the field does not hold.
    WrongType {
        /// What the field takes, in words: "an integer", "a list".
        expected: String,
        /// What was there, in words: "the string \"abc\"", "an object".
        got: String,
    },
    /// A number outside the field's range, or outside what its Rust type
    /// holds.
    OutOfRange {
        /// The number as it was given.
        value: String,
        /// The range it is outside.
        range: Range,
    },
    /// A non-finite float in a field that takes only finite numbers.
    NotFinite {
        /// The value: an infinity or NaN.
        value: f64,
    },
    /// A variant name the enum does not have.
    UnknownVariant {
        /// The name given.
        got: String,
        /// The enum's variant names, in declaration order.
        valid: Vec<&'static str>,
    },
    /// A tagged variant's object without its `"kind"` key.
    MissingKind {
        /// The variant names `"kind"` can take.
        valid: Vec<&'static str>,
    },
    /// A key a values schema lists is missing from a written value
    /// ([`Schema::check_values`](crate::Schema::check_values)).
    MissingKey,
    /// An op choice's object without its `"op"` key.
    MissingOp {
        /// The member ids `"op"` can take.
        valid: Vec<&'static str>,
    },
    /// An op id that is not a member of the op choice's family.
    UnknownOp {
        /// The id given.
        got: String,
        /// The family's member ids, in order.
        valid: Vec<&'static str>,
    },
    /// A setting that another setting of the same value leaves unread.
    NotRead {
        /// Why, in words: "`start` is \"given\", which runs no such stage".
        reason: String,
    },
    /// A property sheet edit that does not fit the field at its path: a
    /// list edit on a field that is not a list, an index past the list's
    /// end, a path into an optional value that is not set.
    CannotEdit {
        /// Why, in words: "the list has 2 elements".
        reason: String,
    },
    /// Text that is not in the text form
    /// ([`Schema::parse_text`](crate::Schema::parse_text)): a key with no
    /// value, a key given twice, a value that is not the JSON it starts as.
    BadText {
        /// Why, in words: "given twice".
        reason: String,
    },
}

/// A settings value that does not fit its schema: the field's path and what
/// was wrong with it.
///
/// Boxed, so a `Result` that carries one stays the size of its `Ok` value
/// beside a pointer.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamsError {
    inner: Box<(ParamPath, ParamsErrorKind)>,
}

impl ParamsError {
    /// An error at `path`.
    pub fn new(path: ParamPath, kind: ParamsErrorKind) -> Self {
        Self {
            inner: Box::new((path, kind)),
        }
    }

    /// The same fault in a value that is itself at `path` in a larger one.
    pub fn under(self, path: &ParamPath) -> Self {
        let (inner, kind) = *self.inner;
        Self::new(path.join(&inner), kind)
    }

    /// Where the fault is.
    pub fn path(&self) -> &ParamPath {
        &self.inner.0
    }

    /// What the fault is.
    pub fn kind(&self) -> &ParamsErrorKind {
        &self.inner.1
    }
}

/// `"a", "b" or "c"`.
pub(crate) fn quoted_list(names: &[&str]) -> String {
    let quoted: Vec<String> = names.iter().map(|name| format!("\"{name}\"")).collect();
    match quoted.split_last() {
        None => "nothing".to_owned(),
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
    }
}

/// A JSON value in words, for "expected …, got …".
pub(crate) fn describe(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => format!("the number {n}"),
        Value::String(s) => format!("the string {s:?}"),
        Value::Array(_) => "a list".to_owned(),
        Value::Object(_) => "an object".to_owned(),
    }
}

impl fmt::Display for ParamsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.path().is_root() {
            write!(f, "the settings value: ")?;
        } else {
            write!(f, "`{}`: ", self.path())?;
        }
        match self.kind() {
            ParamsErrorKind::UnknownKey { known } if known.is_empty() => {
                write!(f, "unknown key; this object takes no keys")
            }
            ParamsErrorKind::UnknownKey { known } => {
                let known: Vec<String> = known.iter().map(|key| format!("`{key}`")).collect();
                write!(f, "unknown key; the keys here are {}", known.join(", "))
            }
            ParamsErrorKind::WrongType { expected, got } => {
                write!(f, "expected {expected}, got {got}")
            }
            ParamsErrorKind::OutOfRange { value, range } => {
                write!(f, "{value} is outside the range {range}")
            }
            ParamsErrorKind::NotFinite { value } => {
                write!(
                    f,
                    "{value} is not finite, and this field takes only finite numbers"
                )
            }
            ParamsErrorKind::UnknownVariant { got, valid } => {
                write!(
                    f,
                    "unknown variant {got:?}; expected {}",
                    quoted_list(valid)
                )
            }
            ParamsErrorKind::MissingKind { valid } => write!(
                f,
                "missing \"kind\", which names the variant: {}",
                quoted_list(valid)
            ),
            ParamsErrorKind::MissingKey => {
                write!(f, "missing, and the schema says it is always written")
            }
            ParamsErrorKind::MissingOp { valid } => write!(
                f,
                "missing \"op\", which names the op: {}",
                quoted_list(valid)
            ),
            ParamsErrorKind::UnknownOp { got, valid } => {
                write!(f, "unknown op {got:?}; expected {}", quoted_list(valid))
            }
            ParamsErrorKind::NotRead { reason } => write!(f, "not read: {reason}"),
            ParamsErrorKind::CannotEdit { reason } | ParamsErrorKind::BadText { reason } => {
                write!(f, "{reason}")
            }
        }
    }
}

impl std::error::Error for ParamsError {}
