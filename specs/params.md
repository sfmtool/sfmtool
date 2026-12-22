# Settings described for every surface: `sfmtool-params`

A settings struct, such as the options of a normal-fitting step, is written
once in Rust, with a doc comment and a default for each field. Everything
outside Rust that offers those settings needs the same facts again: a JSON
interface needs the keys and their types, a check of a value needs each
field's range, a form shown to a person needs labels, units and defaults.
`sfmtool-params` reads those facts from the struct itself. A struct that
derives `Params` has a **schema**, a list of its fields, each with its wire
name, doc comment, **field type**, default, unit, range and display hints; it
converts to and from a JSON value; and it checks its own ranges, with errors
that name the field by its path. The crate is the first part of the
operations design in [drafts/operations.md](drafts/operations.md), which
proposes building every surface of an operation from one definition; this
spec describes what is built, and that draft the rest.

The crate depends on `std` and `serde_json` and on no sfmtool crate, as
[`sfmtool-progress`](../crates/sfmtool-progress/src/lib.rs) does not, so that
the format crates, `sfmtool-core` and everything above can describe their
settings with it. No crate of the workspace uses it yet.

## Rust API

The library is [`crates/sfmtool-params`](../crates/sfmtool-params/src/lib.rs)
and its derive is
[`crates/sfmtool-params-derive`](../crates/sfmtool-params-derive/src/lib.rs),
which the library re-exports, as `serde` re-exports its derive. The library
also re-exports `serde_json`, so a caller and the derive's expansion name the
same `Value`.

```rust
pub trait ParamField: Sized {
    fn field_type() -> FieldType;
    fn field_type_from(defaults: &Self) -> FieldType;
    fn to_field_value(&self) -> Value;
    fn from_field_value(value: &Value, path: &ParamPath) -> Result<Self, ParamsError>;
    fn update_from_field_value(&mut self, value: &Value, path: &ParamPath)
        -> Result<(), ParamsError>;
    fn check_field(&self, constraints: &Constraints, path: &ParamPath)
        -> Result<(), ParamsError>;
}

pub trait Params: ParamField + Default {
    fn schema() -> Schema;
    fn schema_from(defaults: &Self) -> Schema;
    fn to_value(&self) -> Value;
    fn from_value(value: &Value) -> Result<Self, ParamsError>;
    fn check(&self) -> Result<(), ParamsError>;
}

pub trait NumericField: ParamField { fn limit_from_int(value: i128) -> Limit; }
pub trait FloatField: NumericField {}

pub struct Schema { pub fields: Vec<Field> }
impl Schema {
    pub fn field(&self, name: &str) -> Option<&Field>;
    pub fn to_json(&self) -> Value;
    pub fn to_json_schema(&self) -> Value;
}

pub struct Field {
    pub name: &'static str,
    pub doc: &'static str,
    pub field_type: FieldType,
    pub default: Option<Value>,
    pub unit: Option<&'static str>,
    pub quantity: Option<&'static str>,
    pub range: Option<Range>,
    pub allow_non_finite: bool,
    pub log_scale: bool,
    pub advanced: bool,
}

#[non_exhaustive]
pub enum FieldType {
    Bool,
    Integer { min: i128, max: i128 },
    Float,
    String,
    Enum { variants: Vec<Variant> },
    Struct(Schema),
    Optional(Box<FieldType>),
    List(Box<FieldType>),
    TaggedVariant { variants: Vec<Variant> },
}

pub struct Variant { pub name: &'static str, pub doc: &'static str, pub fields: Schema }
pub struct Range { pub start: Option<Limit>, pub end: Option<Limit>, pub end_inclusive: bool }
pub enum Limit { Integer(i128), Float(f64) }
pub struct Constraints { pub range: Option<Range>, pub allow_non_finite: bool }

pub struct ParamsError { /* boxed path and kind */ }
impl ParamsError {
    pub fn new(path: ParamPath, kind: ParamsErrorKind) -> Self;
    pub fn path(&self) -> &ParamPath;
    pub fn kind(&self) -> &ParamsErrorKind;
}
pub struct ParamPath { /* segments */ }
pub enum PathSegment { Key(String), Index(usize) }
#[non_exhaustive]
pub enum ParamsErrorKind { UnknownKey { .. }, WrongType { .. }, OutOfRange { .. },
    NotFinite { .. }, UnknownVariant { .. }, MissingKind { .. }, MissingField }
```

**Two traits, because a field is not always a struct.** `ParamField` is what
the Rust type of a field implements: `bool`, the integer types (`u8` to `u64`,
`usize`, `i8` to `i64`, `isize`), `f32`, `f64`, `String`, `Option<T>`,
`Vec<T>`, and any type that derives `Params`. Dispatch is by this trait, so a
field whose type is another settings struct needs no attribute to be shown as
a group: its field type is `Struct` because its type implements `ParamField`
that way. `Params` is the whole settings struct, the thing a caller converts
and checks. Its methods are named apart from `ParamField`'s (`to_value`
against `to_field_value`) because a struct implements both, and two methods
of one name would make every call ambiguous.

**The dynamic value is `serde_json::Value`.** Every surface that takes settings
from outside Rust speaks JSON or something that maps onto it (MCP, a pipeline
file, a Python dictionary), so a value type of this crate's own would only be
converted to JSON at each of them.

**`from_value` starts from `Default`.** A key the object lacks keeps the
field's value from `Self::default()`, so a caller writes only what it changes,
and the struct's `impl Default` stays the one home of every default. A nested
struct is updated in place rather than replaced: `{ "fit": { "localize": {
"window": 5 } } }` changes that one field and keeps the enclosing struct's
default for the rest of `fit`, which can differ from `FitOptions::default()`.
A key the schema does not know is refused rather than ignored, because a
misspelt setting that is silently dropped runs the default the caller meant
to change. `from_value` reads the value and then runs `check`; `check` alone
validates a struct a Rust caller built directly.

**A schema states the defaults `from_value` uses.** A field's
`Field::default` is its value in `Self::default()`. For a field whose type is
another settings struct, the nested schema's defaults are that field's value
in the enclosing default, not the nested type's own `Default`, at every depth:
`Params::schema_from(defaults)` builds a schema from a given default, and
`ParamField::field_type_from(defaults)` gives a nested struct's field type
from the enclosing default's value of it, so in the `fit` example above
`fit.localize.window` has the default the enclosing struct gives it. Under an
`Option` or a `Vec`, `from_value` builds a struct from its own `Default`,
since there is no enclosing value to update, so there the nested schema's
defaults are the nested type's own; the `Option` or `Vec` field's own
`Field::default` is still its value in the enclosing default.

**Errors carry a path, not a message alone.** `ParamsError` names the field
as a path (`fit.localize.sampler`, `points[3]`), so a surface can attach the
error to the row or key it came from, and its `Display` says what was wrong
in plain words. It is boxed so that `Result<T, ParamsError>` stays small.
No input to any function of the crate panics.

**`NumericField` and `FloatField` exist for the compiler.** The derive's
expansion asks for them where an attribute needs a number (`range`,
`log_scale`) or a float (a float limit, `allow_non_finite`), so a `range` on
a `String` field is a compile error at the attribute, with the message
"`std::string::String` is not a number, so its field takes no `range` or
`log_scale`".
`Option<T>` and `Vec<T>` implement them where `T` does, and the range then
holds for each number in them.

Example:

```rust
use sfmtool_params::serde_json::json;
use sfmtool_params::Params;

/// How a window is searched.
#[derive(Debug, Clone, PartialEq, Params)]
pub struct SearchOptions {
    /// Side of the window, px.
    #[param(range = 1..=2048, unit = "px")]
    pub window: u32,
    /// A reading under this score is refused.
    #[param(range = -1.0..=1.0, advanced)]
    pub min_score: f64,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self { window: 7, min_score: 0.5 }
    }
}

let options = SearchOptions::from_value(&json!({ "window": 9 }))?;
assert_eq!(options, SearchOptions { window: 9, min_score: 0.5 });

let error = SearchOptions::from_value(&json!({ "window": 0 })).unwrap_err();
assert_eq!(error.to_string(), "`window`: 0 is outside the range 1..=2048");

let input_schema = SearchOptions::schema().to_json_schema();
```

## Field types

A **field type** is what the schema says a field holds; it is not the field's
Rust type. `u8` and `u64` are both `Integer`, with the bounds of the Rust type
as `min` and `max`; `f32` and `f64` are both `Float`. The field types and
their JSON form:

| Field type | Rust types | JSON |
|------------|-----------|------|
| `Bool` | `bool` | `true`, `false` |
| `Integer { min, max }` | the integer types | a number with no fraction; `3.0` is taken as 3, as JSON Schema's `integer` takes it, and `2.5` or a number outside the Rust type is refused |
| `Float` | `f32`, `f64` | a number, or one of the strings `"inf"`, `"-inf"`, `"nan"`, since a JSON number cannot be infinite or NaN; an `f32` is written through its shortest decimal, so `0.1` stays `0.1` |
| `String` | `String` | a string |
| `Enum { variants }` | an enum deriving `Params` whose variants carry no data | the variant's wire name, a string |
| `Struct(schema)` | a struct deriving `Params` | an object, one key per field |
| `Optional(item)` | `Option<T>` | `null`, or the item |
| `List(item)` | `Vec<T>` | a list |
| `TaggedVariant { variants }` | an enum deriving `Params` with a variant that carries named fields | `{ "kind": <variant wire name>, …fields }` |

A tagged variant's fields have no default, since Rust gives a variant none:
each is required, and its `Field::default` is `None`. A variant with no fields
in such an enum is written `{ "kind": "…" }`. A field named `kind` in a
variant is a compile error. An `Option` or tagged variant is replaced whole by
`from_value`, unlike a struct.

`FieldType` is `#[non_exhaustive]`. The draft's other field types, an op
choice, an element reference, a path and the geometric types, are added with
the first operation that needs one
([drafts/operations.md § Field types](drafts/operations.md#field-types)).

## Attributes

`#[derive(Params)]` reads `///` doc comments and `#[param(…)]` attributes. A
field takes:

| Attribute | Meaning |
|-----------|---------|
| `range = a..=b`, `a..b`, `a..`, `..b`, `..=b` | The values a number may take. The limits are number literals, a leading `-` allowed; an integer literal on a float field is a float limit, and a float literal on an integer field is a compile error. The start is inclusive, as in Rust. |
| `unit = "…"` | The unit of a number, such as `"px"` or `"deg"`. |
| `quantity = "…"` | What a number measures, where two quantities share a unit. |
| `log_scale` | Show the number on a logarithmic scale. Numeric fields only. |
| `advanced` | Show the field in a property sheet's collapsed section. |
| `allow_non_finite` | Take infinity and NaN. Float fields only. |
| `rename = "…"` | The wire name, in place of the Rust field name. |
| `skip` | Not a setting: absent from the schema and from `to_value`, and in `from_value` it keeps its value from `Default`. It takes no other attribute. |

A variant takes `rename` alone; its wire name is otherwise the snake case of
its Rust name (`GrownPlane` is `grown_plane`, `HTTPServer` is `http_server`).
A field's or variant's doc comment becomes its `doc`: the lines joined with
newlines, each without the space after `///`, and the whole trimmed.

An unknown attribute, an attribute given twice, a range that is not literal
or is empty, two fields or variants with one wire name, a generic type, a
tuple struct, a tuple variant and `#[param]` on the type itself are compile
errors at the attribute's span. The derive needs `Default` on a struct;
without it the expansion does not compile.

**A float is finite unless the field says otherwise.** `check` refuses an
infinite or NaN float in a field without `allow_non_finite`. Where it is
allowed, the range holds for finite values only. Some core settings hold an
infinity on purpose: `BundleSolveOptions::guard_sigmas` is `f64::INFINITY`
for no guard
([`bundle_adjust/inclusion.rs`](../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion.rs)),
a cell gate turns off with `min_cell_zncc: f32::NEG_INFINITY`
([`masked_plane/cells.rs`](../crates/sfmtool-core/src/bench/normal/masked_plane/cells.rs)),
and several of `KeypointLocalizeParams`' and `ClusterRefineParams`' gates read
"0 or non-finite is off"; those fields take `allow_non_finite` when they
derive `Params`.

## Errors

| `ParamsErrorKind` | When | Example `Display` |
|-------------------|------|-------------------|
| `UnknownKey { known }` | an object has a key the schema does not list | `` `fit.max_turn_deg`: unknown key; the keys here are `localize`, `max_turn`, `guard_sigmas` `` |
| `WrongType { expected, got }` | the JSON type is not the field's | `` `fit.localize.window`: expected an integer, got the number 1.5 `` |
| `OutOfRange { value, range }` | a number outside the field's range, or outside its Rust type | `` `weights[1]`: 1.5 is outside the range 0.0..=1.0 `` |
| `NotFinite { value }` | infinity or NaN where the field takes finite numbers only | `` `fit.max_turn`: inf is not finite, and this field takes only finite numbers `` |
| `UnknownVariant { got, valid }` | a name that is not one of the enum's | `` `fit.localize.sampler`: unknown variant "cubic"; expected "bilinear", "nearest" or "lanczos3" `` |
| `MissingKind { valid }` | a tagged variant's object without `"kind"` | `` `starts[1]`: missing "kind", which names the variant: "here", "at_pixel" or "ring" `` |
| `MissingField` | a tagged variant's field is missing | `` `start.y`: missing, and this variant's fields have no default `` |

An error at the root of the value, such as an array where an object belongs,
reads "the settings value: expected an object, got a list".

## JSON

`Schema::to_json_schema` writes the JSON Schema, a subset of draft 2020-12, of
the object `from_value` takes, for an MCP tool's input schema. A struct is
`{ "type": "object", "properties": …, "additionalProperties": false }` with no
`required` list, since every field has a default; each property carries
`description` from the doc comment and `default`, the default `from_value`
gives a missing key: inside a struct nested directly in a struct, the
enclosing default's value, and inside a struct under an `Option` or a `Vec`,
the nested type's own (see [Rust API](#rust-api)). An integer has `minimum` and
`maximum`, the Rust type's bounds narrowed by the range; a float has
`minimum` and `maximum` or `exclusiveMaximum`, and a float that allows
non-finite values is a `oneOf` of that number and the three strings. An enum
is a string with `enum`; an optional value is a `oneOf` with `{ "type": "null"
}`; a list is an `array` with `items`, the range carried down to them. A
tagged variant is a `oneOf` of one object per variant, with `"kind": {
"const": … }`, its fields `required`, and its doc as `description`.

`Schema::to_json` writes the schema in full, with what JSON Schema has no word
for (unit, quantity, log scale, advanced), as a list of fields:
`{ "name", "doc", "type", "default", "unit", "quantity", "range",
"allow_non_finite", "log_scale", "advanced" }`, with `type` the field type as
`{ "type": "integer", "min": …, "max": … }`, `{ "type": "list", "item": … }`
and so on. Both keep the order the struct declares its fields in.

## Testing

[`tests/derive.rs`](../crates/sfmtool-params/tests/derive.rs) derives
`Params` on nested structs, a unit enum and a tagged variant, as a crate
outside the library does, and checks the round trip through JSON, defaults
for missing keys, each error with its path, `skip`, `rename`, the doc
comments, the JSON Schema of a small struct against an expected value, and
that a schema's nested defaults are those `from_value` uses, one and two
levels deep and under an `Option` and a `Vec`.
The library's unit tests cover the `ParamField` implementations of the Rust
types directly. The derive crate's unit tests call its expansion on bad
attributes and check each compile error's message; the errors that depend on
a field's Rust type are trait bounds only the compiler reports, and no test
compiles a failing crate, since the workspace has no compile-fail test
harness.
