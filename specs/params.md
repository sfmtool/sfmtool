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
that name the field by its path. The crate also holds the **property sheet
model**, the rows a form of the settings shows, built from a schema and a
value with no widget toolkit in it, and the edits a form applies back to the
value. The same schema language describes what an operation reports: a
struct that derives `Values` has a schema of its fields and writes itself as
JSON, with no default and no range, since a measurement is reported as it
came out. And a field of field type **op choice** chooses one op of a family
together with that op's params. The crate is the first part of the
operations design in [drafts/operations.md](drafts/operations.md), which
proposes building every surface of an operation from one definition; this
spec describes what is built, [ops.md](ops.md) the ops built on it, and that
draft the rest.

The crate depends on `std` and `serde_json` and on no sfmtool crate, as
[`sfmtool-progress`](../crates/sfmtool-progress/src/lib.rs) does not, so that
the format crates, `sfmtool-core` and everything above can describe their
settings with it. `sfmtool-core` derives `Params` on the two normal steps'
settings structs, on the bench's `FitOptions` and every settings type inside
it, and on the optical flow's `DisFlowParams`, and `Values` on the steps'
report, `NormalReport`, and Refine All Normals' report, with every type
inside them. [`sfmtool-ops`](ops.md) reads both, and the surfaces that take an
op's settings, the viewer, its MCP tools, the Python bindings and `sfm xform`,
read the settings' schemas through it.

## Rust API

The library is [`crates/sfmtool-params`](../crates/sfmtool-params/src/lib.rs)
and its derive is
[`crates/sfmtool-params-derive`](../crates/sfmtool-params-derive/src/lib.rs),
which the library re-exports, as `serde` re-exports its derive. The library
also re-exports `serde_json`, so a caller and the derive's expansion name the
same `Value`.

```rust
pub trait ValueField {
    fn field_type() -> FieldType;
    fn to_field_value(&self) -> Value;
}

pub trait ParamField: ValueField + Sized {
    fn field_type_from(defaults: &Self) -> FieldType;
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

pub trait Values: ValueField {
    fn schema() -> Schema;
    fn to_value(&self) -> Value;
}

pub trait OpFamily: 'static {
    fn choice_type() -> OpChoiceType;
}
pub struct OpChoice<F: OpFamily> { /* op id, params and given params as JSON */ }
impl<F: OpFamily> OpChoice<F> {
    pub fn new(op: &str, params: Value) -> Result<Self, ParamsError>;
    pub fn op(&self) -> &str;
    pub fn params(&self) -> &Value; // every param
    pub fn given(&self) -> &Value;  // those the value had
}

#[non_exhaustive]
pub enum ElementType { Point, Image, Camera }
impl ElementType { pub fn name(self) -> &'static str; } // "point", "image", "camera"
pub mod element { // a type that stands for each element type, with no value
    pub trait Element { const TYPE: ElementType; }
    pub enum Point {} // and Image, Camera
}

pub struct PerElement<E, T> { /* one entry per element, in the order of the elements */ }
pub type PerPoint<T> = PerElement<element::Point, T>;
pub type PerImage<T> = PerElement<element::Image, T>;
pub type PerCamera<T> = PerElement<element::Camera, T>;
impl<E, T> PerElement<E, T> { // Default: no entry
    pub fn of_every_element(entries: Vec<T>) -> Self; // entries[i] is element i's
    pub fn get(&self, index: u32) -> Option<&T>;
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (u32, &T)>;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
}

pub trait NumericField: ParamField {
    const FINITE_BOUNDS: (f64, f64);
    const INTEGER_BOUNDS: Option<(i128, i128)>;
    fn limit_from_int(value: i128) -> Limit;
}
pub trait FloatField: NumericField {}

pub struct Schema { pub fields: Vec<Field> }
impl Schema {
    pub fn field(&self, name: &str) -> Option<&Field>;
    pub fn default_value(&self) -> Value;
    pub fn check_conditions(&self) -> Result<(), ConditionError>;
    pub fn check_defaults(&self) -> Result<(), ParamsError>;
    pub fn check_values(&self, value: &Value) -> Result<(), ParamsError>;
    pub fn to_json(&self) -> Value;
    pub fn to_json_schema(&self, how: &str) -> Value;
    pub fn parse_text(&self, text: &str) -> Result<Value, ParamsError>;
    // As parse_text, with only the settings the text gives.
    pub fn parse_given_text(&self, text: &str) -> Result<Value, ParamsError>;
    pub fn describe_text(&self) -> String;
}

impl FieldType { pub fn to_json_schema(&self, how: &str) -> Value; }
impl OpChoiceType { pub fn parse_text(&self, text: &str) -> Result<Value, ParamsError>; }

pub fn choice_settings(settings: &[(&'static str, FieldType)], setting: &str, choice: &str)
    -> Result<Value, ParamsError>;

pub struct Field {
    pub name: &'static str,
    pub label: &'static str,
    pub doc: &'static str,
    pub field_type: FieldType,
    pub default: Value,
    pub unit: Option<&'static str>,
    pub quantity: Option<&'static str>,
    pub range: Option<Range>,
    pub allow_non_finite: bool,
    pub log_scale: bool,
    pub advanced: bool,
    pub show_if: Option<ShowIf>,
}

pub struct ShowIf { pub field: &'static [&'static str], pub equals: Option<&'static str> }

#[non_exhaustive]
pub enum FieldType {
    Bool,
    Integer { min: i128, max: i128 },
    Float { width: FloatWidth },
    String,
    Enum { variants: Vec<Variant> },
    Struct(Schema),
    Optional(Box<FieldType>),
    List(Box<FieldType>),
    PerElement { element: ElementType, item: Box<FieldType> }, // in a values schema only
    TaggedVariant { variants: Vec<Variant> },
    OpChoice(OpChoiceType),
}
impl FieldType { pub fn default_value(&self) -> Value; }

pub struct OpChoiceType {
    pub family: &'static str,
    pub default: &'static str,
    pub members: Vec<OpChoiceMember>,
}
impl OpChoiceType {
    pub fn member(&self, id: &str) -> Option<&OpChoiceMember>;
    pub fn ids(&self) -> Vec<&'static str>;
}
pub struct OpChoiceMember {
    pub id: &'static str,
    pub label: &'static str,
    pub doc: &'static str,
    pub good_for: &'static str,
    pub params: Schema,
}

pub struct Variant {
    pub name: &'static str,
    pub label: &'static str,
    pub doc: &'static str,
    pub good_for: &'static str,
    pub fields: Schema,
}
impl Variant { pub fn default_value(&self) -> Value; }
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
    NotFinite { .. }, UnknownVariant { .. }, MissingKind { .. }, MissingKey,
    MissingOp { .. }, UnknownOp { .. }, CannotEdit { .. }, BadText { .. } }
```

The property sheet model's interface is in
[The property sheet model](#the-property-sheet-model).

**Two traits, because a field is not always a struct.** `ParamField` is what
the Rust type of a field implements: `bool`, the integer types (`u8` to `u64`,
`usize`, `i8` to `i64`, `isize`), `f32`, `f64`, `String`, `Option<T>`,
`Vec<T>`, `OpChoice<F>`, and any type that derives `Params`. Dispatch is by this trait, so a
field whose type is another settings struct needs no attribute to be shown as
a group: its field type is `Struct` because its type implements `ParamField`
that way. `Params` is the whole settings struct, the thing a caller converts
and checks. Its methods are named apart from `ParamField`'s (`to_value`
against `to_field_value`) because a struct implements both, and two methods
of one name would make every call ambiguous.

**Writing a field is apart from reading one.** `ValueField` is the half of
`ParamField` that describes and writes a field: its field type and its JSON
value. `ParamField` adds reading the value back, a default to read it onto,
and the range check. A report's fields implement `ValueField` only, since a
report is never read back from JSON and has no meaningful default; besides
every `ParamField` type, `ValueField` is implemented by `&str`, `Box<T>`,
`[T; N]` (a list) and `PerElement<E, T>`, which reports hold, and by any type that
derives `Values`. A type outside the crate whose JSON form is not its Rust form
implements `ValueField` by hand: core's `NormalError` is a string, its
sentence.

**A report is values, not params.** `Values` is to a report what `Params` is
to settings: the schema of its fields and `to_value`. Its schema states no
default (each field's `default` is `null`) and no range, and every float may
be non-finite, because a measured value must be reported as the run measured
it, not refused for leaving a range; a number the run can leave unmeasured is
an `Option`, `null` on the wire, and a list whose entries can be missing is a
list of optional values. `Schema::check_values` checks a value against such a
schema: every field present, with no key the schema lacks, each of its field
type, an enum or variant name one of the schema's, `null` only in an
optional field, and the indexes of a value per element ascending, none twice. A
test of a report calls it on what the report writes, as a
test of settings calls `check_defaults`.

**An op choice carries its member's params.** `OpChoice<F>`'s value is `{
"op": <member id>, "params": { … } }`, the id of one member of the op family
`F` and that member's params. The family is a type implementing `OpFamily`,
whose `choice_type` lists the members with the schema of each one's params:
the crate knows no op, so the registry of ops, in `sfmtool-ops`, supplies the
members when the schema is built ([ops.md](ops.md)). Reading a choice checks
the id against the members and the params against the member's schema, as
`from_value` reads a struct: a missing key takes the member's default, an
unknown key or a value out of range is refused with its path under the
choice (`normal.params.cell_side`), and `params` may be left out. The
choice holds its params as checked JSON rather than as a typed struct,
because which struct they are is known only from the id at run time; the
member turns them into its typed params when it is built.

A choice keeps a param that was given apart from one that was left out, so that
a form can show which settings a person set and take one back out. Its
JSON value holds only the params it was given, so writing a value and reading it
back changes nothing, and the default value of a choice is its member with
`"params": {}`. `OpChoice::given` returns the given params and
`OpChoice::params` every param, the missing ones at the member's defaults.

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

let input_schema = SearchOptions::schema().to_json_schema("");
```

## Field types

A **field type** is what the schema says a field holds; it is not the field's
Rust type. `u8` and `u64` are both `Integer`, with the bounds of the Rust type
as `min` and `max`; `f32` and `f64` are both `Float`, with `width` (`F32` or
`F64`) the precision of the Rust type, so that a value set from outside Rust
is stored as the Rust type holds it. The field types and their JSON form:

| Field type | Rust types | JSON |
|------------|-----------|------|
| `Bool` | `bool` | `true`, `false` |
| `Integer { min, max }` | the integer types | a number with no fraction; `3.0` is taken as 3, as JSON Schema's `integer` takes it, and `2.5` or a number outside the Rust type is refused |
| `Float { width }` | `f32`, `f64` | a number, or one of the strings `"inf"`, `"-inf"`, `"nan"`, since a JSON number cannot be infinite or NaN; an `f32` is written through its shortest decimal, so `0.1` stays `0.1` |
| `String` | `String` | a string |
| `Enum { variants }` | an enum deriving `Params` whose variants carry no data | the variant's wire name, a string |
| `Struct(schema)` | a struct deriving `Params` | an object, one key per field |
| `Optional(item)` | `Option<T>` | `null`, or the item |
| `List(item)` | `Vec<T>` | a list |
| `PerElement { element, item }` | `PerPoint<T>`, `PerImage<T>` and `PerCamera<T>`, in a report only | a list with one object per element: `{ "index": <the element>, …the item's fields }`, or `{ "index": <the element>, "value": <the item> }` where the item is no struct |
| `TaggedVariant { variants }` | an enum deriving `Params` with a variant that carries named fields, or deriving `Values` with a variant that carries data | `{ "kind": <variant wire name>, …fields }` |
| `OpChoice(choice)` | `OpChoice<F>` | `{ "op": <member id>, "params": { …the member's params } }` |

A tagged variant's field has a default, since a property sheet needs one to
fill a variant's fields when the variant is switched: a value that leaves the
field out takes it, as a struct's missing key does, and the field's
`Field::default` states it. Rust gives a variant no default of its own, so the
field's `#[param(default = <expr>)]` gives it, an expression of the field's
Rust type, and without that attribute its Rust type's `Default` does. The
attribute is how a field whose range leaves out the type's `Default` gets a
default inside it, as `#[param(range = 1..=16, default = 1)] count: u8`
does. A field without it needs `Default` on its type; the derive states that
bound with the message "`Mode` has no `Default`, which a tagged variant's
field needs", and a unit enum deriving `Params` gets one by also deriving
`Default` with `#[default]` on a variant.

**Every default fits its own field.** A default is written in Rust, as
`impl Default` or `default = <expr>`, so the compiler does not see it break
the field's `range`. `Schema::check_defaults` checks every default the
schema states against its field, by the rules an edit is checked by: the
struct's fields, those of the structs nested in it, each tagged variant's
fields, and those of a list's or an optional value's struct or tagged
variant, refusing with the field's path (`starts.count`, a list adding no
step). A test of each settings struct calls it, with `check_conditions`. A variant with no fields in such an enum is written `{ "kind":
"…" }`. A field named `kind` in a variant is a compile error. An `Option` or
tagged variant is replaced whole by `from_value`, unlike a struct.

`FieldType::default_value` is the value a new value of a field type starts
from, which the property sheet brings into the field's range and gives a
list element it adds or an optional value it sets
([The property sheet model](#the-property-sheet-model)): `false`, `0`, `0.0`, `""`, `null` and `[]`, as Rust's `Default`
gives them; a struct's field defaults (`Schema::default_value`), which for a
struct under an `Option` or a `Vec` are its own `Default`'s, as `from_value`
builds it there; and for an enum or a tagged variant its first variant, with
that variant's field defaults, since such an enum need not implement
`Default` when it is not a variant's field.

An op choice's default is the family's default member with that member's
defaults.

### A value per element

`PerPoint<T>`, `PerImage<T>` and `PerCamera<T>` are values with one entry per
point, per image and per camera of a reconstruction, such as
what a step did to each point. They are one type, `PerElement<E, T>`, whose `E` names the
element type:

```rust
#[derive(Values)]
struct Turned { turn_deg: f64 }
#[derive(Values)]
struct Report { points: PerPoint<Turned>, turned: usize }

let points = PerPoint::of_every_element(vec![Turned { turn_deg: 1.5 }, Turned { turn_deg: 0.0 }]);
let report = Report { points, turned: 1 };
// { "points": [{ "index": 0, "turn_deg": 1.5 }, { "index": 1, "turn_deg": 0.0 }], "turned": 1 }
```

It is a field type of its own, and not a list of structs with a field `index`,
so that a surface can tell from the schema alone which values are per element, and by
which element type: a
property sheet, a reply that leaves the long values out, or a table column need
no name of an op's field. Which reconstruction the indexes name is the rule of
the op that reports it: the one the run returned
([ops.md](ops.md#why-it-is-shaped-this-way)).

A value whose indexes name the input as it was given, for what a run found of the
elements it removed, is in [drafts/operations.md § Values keyed to an object's
elements](drafts/operations.md#values-keyed-to-an-objects-elements).

The entries of a `PerElement` are those of elements 0, 1, 2 and so on, without gaps: the
reconstruction that a run returns has no pending edits. An entry is written with its
index so that it still names its element when a caller sorts or filters the list. The
entries ascend by index and no index is there twice, which `check_values` checks. A
struct with a field whose wire
name is `index` cannot be an entry, since it would overwrite the element's index;
it does not compile, by a const assertion that reads a hidden const of
`ValueField`, as for `kind` in a variant ([Attributes](#attributes)).

`Schema::to_json` writes the type as
`{ "type": "per_element", "element": "point", "item": … }`. The doc of an entry's `index`
says which element of which reconstruction it is. The
JSON Schema, a property sheet and the text form treat it as the list it is on
the wire.

`FieldType` is `#[non_exhaustive]`. The draft's other field types, an
element reference, a path and the geometric types, are added with the first
operation that needs one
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
| `label = "…"` | The name a property sheet shows. Without it the label is the wire name in sentence case, `_` read as a space and the first letter a capital: `spot_window` is "Spot window". |
| `show_if = "field"`, `show_if = "field == value"` | Show the field in a property sheet only when another field of the same struct has a value: the first form when that field, a bool, is `true`; the second when that field's wire value is `value`, an enum's variant name, a tagged variant's `kind` or a string. The field is a sibling's wire name, or a dotted path from a sibling struct field into it (`localize.sampler`). See [Show-if conditions](#show-if-conditions). |
| `default = <expr>` | A tagged variant's field only: its default, an expression of the field's Rust type, in place of that type's `Default` (see [Field types](#field-types)). A struct's field takes its default from the struct's `Default`, so `default` on one is a compile error. |
| `skip` | Not a setting: absent from the schema and from `to_value`, and in `from_value` it keeps its value from `Default`. It takes no other attribute. |

A variant takes `rename`, `label` and `good_for`; its wire name is otherwise the
snake case of its Rust name (`GrownPlane` is `grown_plane`, `HTTPServer` is
`http_server`), and its label that wire name in sentence case. `good_for = "…"`
says what the variant is best at, when it does poorly and what it costs, for a
reader choosing between the variants
([Alternatives](#alternatives-are-listed-and-their-settings-given-on-request)).
A variant with settings of its own and no `good_for` is a compile error. A
field's or variant's doc comment becomes its `doc`: the lines joined with
newlines, each without the space after `///`, and the whole trimmed. A person
reads it as a tooltip or a command's help, so it is in plain words and names
other settings by their wire names: it holds no Rust path (`::`), rustdoc link,
`None` or `Some`, and it does not repeat the default, which every surface shows
beside it. What only a Rust reader needs goes in a `//` comment after it, which
the schema does not take. A test in `sfmtool-ops` checks the texts of every
registered op.

An unknown attribute, an attribute given twice, a range that is not literal
or is empty, an empty `label`, a malformed `show_if` or one whose first name
is not another field of the struct, `default` on a struct's field, a `range`
limit the field's Rust type cannot hold, two fields or variants with one wire
name, a generic type, a tuple struct, a tuple variant and `#[param]` on the
type itself are compile errors at the attribute's span. A limit outside the
type is found by a const assertion the expansion emits per limit, with
`NumericField`'s `FINITE_BOUNDS` and `INTEGER_BOUNDS`, since the macro does
not know the type's bounds: `#[param(range = 1e39..)] above: Option<f32>`
fails with "the `range` limit 1e39 of field `above` is outside the values
of its type `Option<f32>`", and `range = 300..` on a `u8` likewise. The
derive needs `Default` on a struct;
without it the expansion does not compile.

`#[derive(Values)]` reads `#[value(…)]` attributes, of which a field takes
`rename`, `label`, `unit`, `quantity`, `advanced`, `skip` and `with = path`,
and a variant `rename` and `label`. `with` names a function from a reference
to the field to a type that implements `ValueField`, for a field whose Rust
type implements none: core writes a `nalgebra` vector as `[x, y, z]` with it.
An `advanced` list is one that can be long, such as the sites of a run of Fill Surface
Gaps: a surface gives its count and reads the entries on request, as it does a value per
point ([ops.md](ops.md#the-surfaces)).
A `skip` field is not a value, for what a report carries that no surface
shows, such as a per-cell state or a raster. Beside unit variants and
variants with named fields, a values enum takes a variant with one unnamed
field: its value is the field's struct fields after `kind`, or, where the
field is not a struct, `kind` and a field `value`, so `Refused(&'static str)`
writes `{ "kind": "refused", "value": "…" }`. A struct there with a field
whose wire name is `kind` would overwrite the tag, so it does not compile: the
macro does not see the struct's fields, and a const assertion the expansion
emits per such variant reads whether the struct has one from a hidden const of
`ValueField`, which both derives set. The derive takes no `range`,
`default`, `show_if`, `log_scale` or `allow_non_finite`, and refuses each as
an unknown attribute, since a report has no default and no range and every
float may be non-finite.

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

`ParamsError::under` gives the same fault in a value that is part of a larger
one, its path after the part's.

| `ParamsErrorKind` | When | Example `Display` |
|-------------------|------|-------------------|
| `UnknownKey { known }` | an object has a key the schema does not list | `` `fit.max_turn_deg`: unknown key; the keys here are `localize`, `max_turn`, `guard_sigmas` `` |
| `WrongType { expected, got }` | the JSON type is not the field's | `` `fit.localize.window`: expected an integer, got the number 1.5 `` |
| `OutOfRange { value, range }` | a number outside the field's range, or outside its Rust type | `` `weights[1]`: 1.5 is outside the range 0.0..=1.0 `` |
| `NotFinite { value }` | infinity or NaN where the field takes finite numbers only | `` `fit.max_turn`: inf is not finite, and this field takes only finite numbers `` |
| `UnknownVariant { got, valid }` | a name that is not one of the enum's | `` `fit.localize.sampler`: unknown variant "cubic"; expected "bilinear", "nearest" or "lanczos3" `` |
| `MissingKind { valid }` | a tagged variant's object without `"kind"` | `` `starts[1]`: missing "kind", which names the variant: "here", "at_pixel" or "ring" `` |
| `MissingKey` | `Schema::check_values` finds a field missing from a report's value | `` `outcome`: missing, and the schema says it is always written `` |
| `MissingOp { valid }` | an op choice's object without `"op"` | `` `normal`: missing "op", which names the op: "grown_plane_normal", … `` |
| `UnknownOp { got, valid }` | an op choice's `"op"` that is not a member of its family | `` `normal.op`: unknown op "guess"; expected "grown_plane_normal", … `` |
| `CannotEdit { reason }` | a property sheet edit that does not fit the field at its path | `` `weights`: the list has 1 element, so it has no element 3 `` |
| `BadText { reason }` | the [text form](#the-text-form) of a value that does not read as `KEY=VALUE` pairs | `` `spot_window`: given twice `` |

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
the nested type's own (see [Rust API](#rust-api)). A struct nested directly in
a struct carries a `default` of its own only where the enclosing default
differs from its fields' defaults, which otherwise say the same. An integer has `minimum` and
`maximum`, the Rust type's bounds narrowed by the range; a float has
`minimum` and `maximum` or `exclusiveMaximum`, and a float that allows
non-finite values is a `oneOf` of that number and the three strings. An enum
is a string with `enum`; an optional value is a `oneOf` with `{ "type": "null"
}`; a list is an `array` with `items`, the range carried down to them. A
tagged variant is an object whose `kind`, alone `required`, is a string with
the variants' names as `enum` and what each is good for as `description`; it
takes other keys where a variant has settings. An op choice is an object with
`op`, alone `required`, a string with the members' ids as `enum` and what each
is good for as `description`, and `params`, an open object. The settings of a
variant or a member are not in the schema, by the rule below; `how` is the
sentence, given by the caller, that says how a reader gets them, and it ends
the description of `params` or of the variant. A value's keys are checked by
`from_value` all the same, so an open object is refused for a key it does not
know when it is read.

`Schema::to_json` writes the schema in full, with what JSON Schema has no word
for (label, unit, quantity, log scale, advanced, show-if), as a list of
fields: `{ "name", "label", "doc", "type", "default", "unit", "quantity",
"range", "allow_non_finite", "log_scale", "advanced", "show_if" }`, where
`show_if`, present only on a field that has one, is `{ "field":
"localize.sampler", "equals": "nearest" }` or `"equals": null` for the bool
form, and a variant is `{ "name", "label", "doc", "good_for" }` (with `"fields"` in a
tagged variant); an op choice is `{ "type": "op_choice", "family",
"default", "members": [{ "id", "label", "doc", "good_for", "fields" }] }`; `type` is the field type as
`{ "type": "integer", "min": …, "max": … }`, `{ "type": "float", "width":
"f32" }`, `{ "type": "list", "item": … }` and so on. Both keep the order the struct declares its fields in.

## Alternatives are listed, and their settings given on request

Where a setting is a choice between alternatives that have settings of their
own, a tool's schema lists the alternatives with what each is for, and an
alternative's own settings are given on request. The alternatives are the
members of an op choice and the variants of a tagged variant. The rule holds
for every such choice, whatever its size: a reader chooses between
alternatives first, and needs the settings of only the one chosen, while a
client loads a tool's schema whole in every session.

The same rule holds one level down, for the groups of settings inside an
alternative. A reply gives the alternative's own settings in full and lists
each group nested in it by name, with the first sentence of its doc and how many
settings it holds, and none of those settings. The caller opens a group by its
path, and that reply follows the same rule. There is no size cutoff, so
whether a group is listed or written out never depends on how large it is.

What an alternative is for is its **good for** text: what it is best at, when
it does poorly or refuses, and what it costs beside the others. It is apart
from `doc`, which says how the alternative works. Its first sentence can stand
alone, for a place with room for one. It is required: the derive refuses a
variant that has settings and no `good_for`, and a test in `sfmtool-ops` goes
through every alternative of the registered ops' params and refuses an empty
one. It is written once, on the variant or in the op's `OpMeta`
([ops.md](ops.md)), and every surface reads it from there.

`choice_settings` gives one alternative's settings. `settings` are a tool's
settings that are choices, `setting` the dotted path of one of them and
`choice` the alternative's name:

```rust
let normal = FieldType::OpChoice(TrackNormalFamily::choice_type());
let reply = choice_settings(&[("normal", normal)], "normal", "grown_plane_normal")?;
```

The reply is `{ "setting", "choice", "label", "description", "good_for",
"path", "settings" }`. `path` is where the settings go in the value,
`normal.params`, and `settings` has one entry per setting, `{ "key", "type",
"minimum", "maximum", "enum", "default", "unit", "quantity", "description" }`
with the keys that apply, its `key` the setting's name below `path`.

A group's entry is `{ "key", "type", "description", "group" }`, where `group`
is `{ "setting_count", "setting", "choice" }`: `setting` and `choice` are the
arguments that open it, and `setting_count` counts the settings of the groups
inside it too, and a choice as one setting. The entry of a group that can be off
also has `on_by_default`; the reply that opens it gives its settings at the
values they take when it is on, and says in `only_when` that they count while
it is an object.

A choice inside the alternative is listed by the same rule: its entry has
`alternatives`, each `{ "name", "good_for", "setting", "choice" }`, whose
`setting` and `choice` are the arguments that open that alternative. A nested
`choice` names each alternative on the way, joined with dots, because a path such as
`normal.params.tile.window` does not say which op it is under: `grow.gaussian`
for the variant `gaussian` of a `window` in the group `tile` of an op `grow`. A
`setting` that goes on past the last choice names a group,
`normal.params.tile`. An unknown setting or alternative is refused
with the names there are.

Each surface applies the rule in its own form: the MCP tools list the
alternatives and `get_choice_settings` gives the settings
([gui/mcp-server.md](gui/mcp-server.md)); `sfm xform`'s help lists the ops and
`--op-help OP` gives the settings
([cli/reconstruction/xform/refine-normals-command.md](cli/reconstruction/xform/refine-normals-command.md)),
as Python's `sfmtool.ops.op_help` does, both with every group written out, since
a person can scroll through the text and the command line has no second call
that opens a group;
and a property sheet shows the alternatives as choices and only the selected
one's rows ([below](#the-property-sheet-model)).

## The text form

A command line gives a settings value as text: `Schema::parse_text` reads
`KEY=VALUE` pairs separated by commas over the schema's defaults, and
`OpChoiceType::parse_text` reads an op id in front of them,
`[OP][,KEY=VALUE]...`:

```
masked_plane_normal,colour_reading=on,resolution=32
```

Both return the JSON value that `from_value` takes: a settings struct's with
every key (`Schema::parse_given_text` gives one with only the settings the text
gives), and an op choice's with only the params the text gives, as any value
of an op choice has: `part={}`, for a group `part`, gives none, as
`{"part": {}}` does. With no op the pairs are the family's default member's, so the empty text is that
member at its defaults. The paths of an error under an op choice are relative
to the member's params, as the keys are, and an op that is no member is
refused at `op`.

A key is a field's name, with dots for a field of a nested group. How a value
is written depends on the field type the schema gives the key. The examples are
of a settings struct with a field of each type:

| Field type | Written | Example |
|---|---|---|
| bool | `on`, `true`, `yes`, `1`, or `off`, `false`, `no`, `0`, in any case | `enabled=off` |
| integer, float | a number; `inf`, `-inf` and `nan` where the field takes them | `max_turn_deg=20` |
| string, enum | the text or the name | `layout=grid` |
| optional | `none` clears it, and any other value is the item's; `"none"` in quotes is the text | `count=none` |
| list, and a value inside one | JSON | `radii=[1,1.5,2]` |
| tagged variant | the variant's name; its fields are keys under it | `part.window=gaussian,part.window.sigma=0.6` |
| op choice, inside a value | the member's id; its params are keys under `params` | `normal=grown_plane_normal,normal.params.resolution=32` |
| struct | no value of its own, only its keys; a JSON object gives the fields it holds together, and no other | `part.side=32` |

A value that starts with `[`, `{` or `"` is JSON, read to its end, so the
commas inside it separate nothing; any other value ends at the next comma. A
group that can be off is turned on by any key under it or by `{}`, which is
the group at its defaults, and off by `none`. The order of the pairs does not
matter: a key and the variant it belongs to can come in either order. Spaces
around a key or a value and blank pairs are ignored. A key given twice, a key
under a group the text turned off, and a key under a group the text gives as a
JSON object are refused, since the text would say two things.

Each pair is one edit of the value, checked as an edit of a property sheet is,
so a range, a type and a name are refused as anywhere else, at the key's path.

`Schema::describe_text` lists the keys for a person: for each one a line
`KEY=DEFAULT  (what it takes, its range, its unit)`, then the first paragraph
of its doc comment, indented. A line's `KEY=DEFAULT` is itself a pair
`parse_text` reads, and the keys of a variant's fields say which variant they
come with. Under a tagged variant's own line it lists the variants that have
settings, each with what it is good for. The keys of a group that is off by default are listed at the values
they take when it is turned on.

## The property sheet model

A form that edits a settings value, such as the viewer's property sheet for an
operation, needs rows: each field's label, tooltip, value, default, range,
whether it is shown, and what is wrong with it. The model in
[`src/sheet.rs`](../crates/sfmtool-params/src/sheet.rs) builds those rows from a
schema and a value, and applies edits to the value; it names no widget, so the
egui renderer in `sfm-explorer` ([gui/property-sheet.md](gui/property-sheet.md))
and any other renderer read the same model. A field's doc comment is Markdown
for rustdoc; `plain_text` gives it as a form shows it, a line per paragraph and
a link as its text, and `first_sentence` gives the first sentence of a text, for
a caller with room for one line. The renderer neutrality is shown by `Sheet::to_text`, a
renderer of a few lines that the tests read as expected output.

```rust
pub struct Sheet { pub root: Group, pub unplaced_problems: Vec<ParamsError> }
impl Sheet {
    pub fn build(schema: &Schema, value: &Value) -> Sheet;
    pub fn problems(&self) -> Vec<&ParamsError>;
    pub fn to_text(&self) -> String;
}

pub struct Group { pub rows: Vec<Row>, pub advanced: Vec<Row> }

pub struct Row {
    pub path: ParamPath,
    pub label: String,
    pub doc: &'static str,
    pub content: RowContent,
    pub unit: Option<&'static str>,
    pub quantity: Option<&'static str>,
    pub range: Option<Range>,
    pub allow_non_finite: bool,
    pub log_scale: bool,
    pub value: Value,
    pub default: Option<Value>,
    pub is_default: Option<bool>,
    pub given: Option<bool>,
    pub hidden: bool,
    pub problem: Option<ParamsError>,
}
impl Row {
    pub fn is_changed(&self) -> bool;
}

#[non_exhaustive]
pub enum RowContent {
    Bool,
    Integer { min: i128, max: i128 },
    Float,
    String,
    Enum { choices: Vec<Choice> },
    Group(Group),
    Optional { inner: Option<Box<Row>> },
    List { elements: Vec<Row> },
    Variant { choices: Vec<Choice>, selected: Option<usize>, fields: Group },
    OpChoice { choices: Vec<Choice>, selected: Option<usize>, params: Group },
}

pub struct Choice {
    pub name: &'static str,
    pub label: &'static str,
    pub doc: &'static str,
    pub good_for: &'static str,
}

pub enum Edit {
    Set(Value),
    Reset,
    SelectVariant(String),
    SelectOp(String),
    SetPresent(bool),
    AddElement,
    RemoveElement(usize),
}
pub fn apply_edit(schema: &Schema, value: &mut Value, path: &ParamPath, edit: Edit)
    -> Result<(), ParamsError>;

pub struct ConditionError { /* path and reason */ }
impl ConditionError {
    pub fn path(&self) -> &ParamPath;
    pub fn reason(&self) -> &str;
}
```

**A sheet is a view of a value, built again after each edit.** The value, as
`Params::to_value` gives it, is the one state; `apply_edit` changes it, and
the caller builds the sheet again. Building one is a walk of the schema and
the value, cheap beside drawing a frame, so a renderer keeps no copy of the
value inside its rows to go stale, and an edit made elsewhere, by an agent or
an undo, shows on the next build with nothing to reconcile.

**The rows follow the struct.** A sheet's root is a `Group` of the struct's
fields in declaration order, with the fields marked `advanced` in the group's
`advanced` list, which a renderer shows in a collapsed section after the
rest. A field whose type is another settings struct is a `Group` row with its
own advanced section. A tagged variant's row has the variant choices, the
selected one, and the selected variant's fields as a group; an op choice's
row has the family's members as choices, the selected one, and the selected
member's params as a group at the path `….params`; each choice carries what it
is good for, and only the selected one's settings have rows
([Alternatives](#alternatives-are-listed-and-their-settings-given-on-request)).
An optional
value's row holds, when it is set, the row of its value at the same path,
since the JSON has no wrapper around it. A list's row holds a row per element,
labelled `[0]`, `[1]`, … and at paths ending in the index. The row's
`content` is the field type as the sheet shows it, with what a widget needs:
an integer's bounds, an enum's choices with their labels and docs.

**Each row says where it differs.** `default` is what `Edit::Reset` gives the
row: the field's `Field::default`, so a nested struct's defaults are the
enclosing struct's ([Rust API](#rust-api)), and a set optional's value shares
its optional's, since the two rows have one path. `is_default` compares the
row's value with it, a group's whole object included. A list element has no
default of its own, so its row and every row inside it have `default` and
`is_default` both `None`, and `Reset` there is refused; the list's own row
says whether the whole list is at its default. Comparing an element with its
item type's zero would mark `0.5` in a list whose default is `[0.5]` as
changed.

An op choice's params hold only the settings they were given, so for a row there,
and in a group of settings there, `given` says whether the value has the
setting's key; a group is given when something in it is. It is `None` for every
other row, inside an optional value, a variant or a list too, since those are
written whole. `Row::is_changed` is what a renderer marks: `given` where the row
has it, and otherwise whether the value differs from its default. A setting given
at its default is therefore marked, and can be reset.

`problem` is what is wrong with the row's value against its field: a wrong type,
a number outside the range or not finite, an unknown variant. A key of the value
that the schema does not know has no row, so it goes to `unplaced_problems`.
`problems` lists every problem; empty, every row fits its field, and
`Params::from_value` stays the final check of the whole value. A key the value
lacks shows its field's default, as `from_value` takes it.

**An edit names a path and is checked before it changes anything.** `apply_edit`
takes the row's `path` and an `Edit`. `Set` checks the new value against the
field there, its type, range, finiteness and variant names, by the rules
`from_value` uses, and stores it in the form `to_value` writes, so `30` in a
float field is stored as `30.0` and compares equal to its default, and an `f32`
field stores the `f32` the number reads as, `0.12345679` for `0.1234567891`,
which is the value `from_value` then holds; a struct's object changes only the
keys it names, and a tagged variant's object takes its missing fields' defaults.
`Reset` sets the field, or a whole group, to its default. Under an op choice's
params it removes the setting's key, and each group that leaves empty, and any
other edit there adds only the key it names: an edit of a setting inside an
optional value, a variant or a list that the params do not hold first writes
that value whole, at its default. `SelectVariant` replaces a tagged variant's
fields with the new variant's defaults, and keeps them when the variant is the
one the value has. `SelectOp` does the same for an op choice: another member's
id sets `op` and resets `params` to that member's defaults, the id it has keeps
them, and an unknown id is refused with the path `….op`; `op` is changed only by
`SelectOp`, so a `Set` on it is refused. A renderer that keeps each member's
edited params when a person switches away and back, as the viewer's does, keeps
them itself, since the value holds one member's params. `SetPresent(true)` sets
an unset optional to its item type's `default_value`, as `from_value` builds a
struct under an `Option` from its own `Default`; `SetPresent(false)` clears it
to `null`. `AddElement` appends the item type's `default_value`; `RemoveElement`
removes by index.

**A new element or optional value starts inside the field's range.** The
item type's `default_value` of a number is zero, which a range can leave
out, so `AddElement` and `SetPresent(true)` move it to the nearest value the
field's range allows: an integer to its range's bounds (`range = 1..` gives
1, `range = ..0` gives -1, the largest integer below an exclusive end), and a
float to an inclusive limit it passes (`range = 0.5..=1.0` gives 0.5), or,
past an exclusive end, to the start, or to one below the end where there is
no start (`range = ..-2.5` gives -3.5), or to the float just below the end
where one below rounds to the end (`range = ..-1e20`). An `f32` field's value is then the
nearest `f32` inside the range, since a limit such as `0.7` lies between two
`f32`s (`range = 0.7..=1.0` gives `0.70000005`, `range = -1.0..=-0.7` gives
`-0.70000005`). The value is written as the field type writes one, so an
infinity is `"inf"` or `"-inf"`, as where only minus infinity is below an
exclusive end at the least finite `f32`. The new value is then checked as
`Set` checks one, and refused with `CannotEdit` if it does not fit, such as a
struct whose own `Default` breaks its fields' ranges, which
`check_defaults` reports too. A range limit the field's Rust type cannot
hold is a compile error ([Attributes](#attributes)); a `Schema` built by
hand can still hold one (`range = 300..` on a `u8`), and the sheet then
refuses the new value, with no panic. A path
reaches through a set optional, so on an `Option<Vec<f64>>` field
`AddElement` adds to the list. An edit that does not fit, a range broken, a
list edit on a bool, an index past the end, a path through an unset optional,
is refused with a `ParamsError` that names the path, and the value is left as
it was. The root path names the whole value: `Reset` there restores every
default.

A variant switch gives the new variant's fields their defaults, which
`check_defaults` has checked against their ranges, so the switched value
fits unless a test of the struct is missing that call.

**Pickers arrive with the field types that need them.** The draft's sheet
model also declares that a field is picked from somewhere, a point from the
3D view, an image, a file ([drafts/operations.md § Pickers in the sheet
model](drafts/operations.md#pickers-in-the-sheet-model)). No field type that
is picked exists yet: the geometric types, the element reference and the
path are added with the first operation that needs each, and their picker
with them.

### Show-if conditions

`#[param(show_if = "…")]` marks a row shown only when another field has a
value. The row stays in the sheet with `hidden` set and its value stays in
the settings value, so a renderer decides whether to leave it out or grey it,
and switching a condition back shows the value the field kept. The condition
reads the struct that holds the field: a sibling by its wire name, or a field
inside a sibling struct by a dotted path, and a key the value lacks reads as
its default. The two forms are the ones the settings have needed: a bool that
turns a group of options on, and an enum whose variant takes options of its
own.

The derive parses the condition at compile time, so a malformed one, a
missing or repeated `==`, a `!=`, a space inside a name, is a compile error,
as is a first name that is not another field of the struct and, for the bool
form on a sibling, a sibling that is not a bool. The rest needs the nested
schemas: that a dotted path's later names exist, that the bool form names a
bool, and that the `==` form names an enum or tagged variant with a variant
of that name, or a string. `Schema::check_conditions` checks those for the
struct and every struct and variant inside it, and a test of each settings
struct that has a condition calls it. A condition it would refuse holds in a
sheet, so a fault never hides a row.

Example:

```rust
use sfmtool_params::serde_json::json;
use sfmtool_params::{apply_edit, Edit, ParamPath, Params, Sheet};

#[derive(Debug, Clone, Copy, PartialEq, Default, Params)]
pub enum Sampler {
    #[default]
    Bilinear,
    #[param(label = "Lanczos (3 lobes)")]
    Lanczos3,
}

#[derive(Debug, Clone, PartialEq, Params)]
pub struct LocalizeOptions {
    pub sampler: Sampler,
    /// Side of the window.
    #[param(range = 1..=2048, unit = "px")]
    pub window: u32,
    #[param(show_if = "sampler == lanczos3", range = 1..=8)]
    pub lobes: u8,
    #[param(advanced, label = "Max shift")]
    pub max_shift_px: f64,
}

impl Default for LocalizeOptions {
    fn default() -> Self {
        Self { sampler: Sampler::Bilinear, window: 7, lobes: 3, max_shift_px: 2.0 }
    }
}

let schema = LocalizeOptions::schema();
schema.check_conditions()?;
schema.check_defaults()?;
let mut value = LocalizeOptions::default().to_value();
apply_edit(&schema, &mut value, &ParamPath::root().key("window"), Edit::Set(json!(9)))?;
assert_eq!(
    Sheet::build(&schema, &value).to_text(),
    "\
Sampler: bilinear
Window: 9 px [changed]
Lobes: 3 [hidden]
Advanced
  Max shift: 2.0
"
);
let options = LocalizeOptions::from_value(&value)?;
```

## Testing

[`tests/derive.rs`](../crates/sfmtool-params/tests/derive.rs) derives
`Params` on nested structs, a unit enum and a tagged variant, as a crate
outside the library does, and checks the round trip through JSON, defaults
for missing keys, each error with its path, `skip`, `rename`, the doc
comments, the JSON Schema of a small struct against an expected value, and
that a schema's nested defaults are those `from_value` uses, one and two
levels deep and under an `Option` and a `Vec`.
[`tests/text_form.rs`](../crates/sfmtool-params/tests/text_form.rs) reads
each field type in each of its spellings, an optional group and a variant with
their keys in any order, an op with its params, and each refusal at its key;
it checks the description of a small struct against an expected text.
[`tests/text_form_round_trip.rs`](../crates/sfmtool-params/tests/text_form_round_trip.rs)
sets every setting of an op with settings of every field type, nested two
groups deep, through the text form and through JSON, the cases made from the
schema, and checks that the two give one value and that none is ignored.
[`tests/disclose.rs`](../crates/sfmtool-params/tests/disclose.rs) opens each
kind of alternative with `choice_settings`, goes from the top to every setting
by the arguments the replies give and finds each once, and checks each refusal
and the names it lists.
[`tests/sheet.rs`](../crates/sfmtool-params/tests/sheet.rs) builds the
sheet of a derived struct with a nested group, advanced fields, conditions of
both forms, an optional value, a list and a tagged variant, and compares its
text with an expected string before and after edits; it checks labels with
and without `label`, `is_default` after an edit and a reset and its absence
in a list element and the rows inside it, each edit, a new element or
optional value moved into a range that leaves out zero (an open start, an
inclusive float range, an exclusive integer end, an exclusive float end
with and without a start, an `f32` start between two `f32`s) and one that
is refused, each kind of refused edit with the value unchanged, a variant
switch, the
problems of a value that does not fit, an `f32` field's value rounded as its
Rust type holds it, `check_conditions` on conditions it refuses, and
`check_defaults` on every test struct and on defaults outside their range,
a variant field's and a nested struct field's among them. The library's unit tests cover the `ParamField` implementations
of the Rust types directly, and the sheet on schemas built by hand, for a
condition naming a missing sibling that the derive would refuse. The derive
crate's unit tests call its expansion on bad attributes, malformed `show_if`
conditions among them, and check each compile error's message; the errors that depend on
a field's Rust type are trait bounds and const assertions only the compiler
reports, and of these only the `kind` field of a variant's struct is tested,
by a doc test.
[`tests/values.rs`](../crates/sfmtool-params/tests/values.rs) derives
`Values` on a report with a unit enum, a tagged variant with a boxed struct
variant and a string variant, `with`, `skip` and a list of optional numbers,
and checks the JSON it writes (`null` for a missing measurement, `"nan"` for
a NaN), its schema (no default, no range, the `with` field's field type), and
`check_values` on what it writes and on values that do not fit, each refused
by path; it checks which structs have a field `kind`, and a `compile_fail`
example in the derive's docs shows one refused in a variant. For
`PerElement` it
checks the JSON of struct entries and of plain ones, that the schema tells such
a value from the rest and names its element type, that an entry is read by the index of
its element, and that `check_values` refuses an entry with no index, two of one index and
entries out of order, by path; the type's docs show an entry struct with a field
`index` refused by the compiler. [`tests/op_choice.rs`](../crates/sfmtool-params/tests/op_choice.rs)
holds a family of two members in a settings struct and checks the schema,
the default, the round trip, a param given at its default told apart from one
left out, a missing `params`, each refusal by path,
the JSON Schema, `check_defaults` and `check_conditions` through it, and the
sheet's text and its edits: selecting a member, editing a member's param,
a reset of the params and of the choice, and the refused edits.
