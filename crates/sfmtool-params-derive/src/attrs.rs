// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Reading `#[param(…)]` and `///` attributes.

use proc_macro2::Span;
use syn::spanned::Spanned;
use syn::{Attribute, Expr, ExprLit, Lit, LitStr, RangeLimits, UnOp};

/// Which derive is reading: `Params`, whose attribute is `#[param(…)]`, or
/// `Values`, whose attribute is `#[value(…)]` and takes fewer keys.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Params,
    Values,
}

impl Mode {
    /// The helper attribute the derive reads.
    pub(crate) fn attr(self) -> &'static str {
        match self {
            Mode::Params => "param",
            Mode::Values => "value",
        }
    }
}

/// The attributes a field takes, as `#[param(…)]` gives them.
#[derive(Default)]
pub(crate) struct FieldAttrs {
    pub(crate) rename: Option<String>,
    pub(crate) range: Option<RangeAttr>,
    pub(crate) unit: Option<String>,
    pub(crate) quantity: Option<String>,
    pub(crate) log_scale: Option<Span>,
    pub(crate) advanced: bool,
    pub(crate) allow_non_finite: Option<Span>,
    pub(crate) skip: bool,
    pub(crate) label: Option<String>,
    pub(crate) show_if: Option<ShowIfAttr>,
    /// `default = <expr>`, which only a tagged variant's field takes.
    pub(crate) default: Option<Expr>,
    /// `with = path`, which only a value field takes: a function from a
    /// reference to the field to a value the schema describes.
    pub(crate) with: Option<syn::Path>,
}

/// `show_if = "field"` or `show_if = "field == value"`, parsed.
pub(crate) struct ShowIfAttr {
    pub(crate) span: Span,
    /// The wire names from the struct that holds the field to the field the
    /// condition reads: `["fit", "sampler"]` for `"fit.sampler == nearest"`.
    pub(crate) path: Vec<String>,
    /// The value after `==`, or `None` for the bool form.
    pub(crate) equals: Option<String>,
}

/// The attributes a variant takes.
#[derive(Default)]
pub(crate) struct VariantAttrs {
    pub(crate) rename: Option<String>,
    pub(crate) label: Option<String>,
    /// `good_for = "…"`, which only a params variant takes.
    pub(crate) good_for: Option<String>,
}

/// One end of a range as written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum LimitLit {
    Int(i128),
    Float(f64),
}

impl LimitLit {
    fn as_f64(self) -> f64 {
        match self {
            LimitLit::Int(i) => i as f64,
            LimitLit::Float(x) => x,
        }
    }
}

/// `range = a..=b` and its spellings.
pub(crate) struct RangeAttr {
    pub(crate) span: Span,
    pub(crate) start: Option<LimitLit>,
    pub(crate) end: Option<LimitLit>,
    pub(crate) end_inclusive: bool,
    /// Whether a limit is a float literal, which only a float field takes.
    pub(crate) float: bool,
}

const FIELD_KEYS: &str = "`range`, `unit`, `quantity`, `log_scale`, `advanced`, \
     `allow_non_finite`, `rename`, `label`, `show_if`, `default` or `skip`";

const VALUE_FIELD_KEYS: &str =
    "`rename`, `label`, `unit`, `quantity`, `advanced`, `skip` or `with`";

/// The keys a value field takes; a value has no default, no range, no
/// condition and no display scale.
const VALUE_KEYS: [&str; 7] = [
    "rename", "label", "unit", "quantity", "advanced", "skip", "with",
];

fn duplicate(span: Span, key: &str) -> syn::Error {
    syn::Error::new(span, format!("`{key}` is given twice"))
}

fn is_mode_attr(attr: &Attribute, mode: Mode) -> bool {
    attr.path().is_ident(mode.attr())
}

/// A field's `#[param(…)]` or `#[value(…)]` attributes.
pub(crate) fn field_attrs(attrs: &[Attribute], mode: Mode) -> syn::Result<FieldAttrs> {
    let mut out = FieldAttrs::default();
    let mut skip_span = None;
    let mut others = None;
    for attr in attrs.iter().filter(|a| is_mode_attr(a, mode)) {
        attr.parse_nested_meta(|meta| {
            let span = meta.path.span();
            let key = meta
                .path
                .get_ident()
                .map(|i| i.to_string())
                .unwrap_or_default();
            if key != "skip" {
                others.get_or_insert(span);
            }
            if mode == Mode::Values && !VALUE_KEYS.contains(&key.as_str()) {
                return Err(meta.error(format!(
                    "unknown `value` attribute; a value field takes {VALUE_FIELD_KEYS}"
                )));
            }
            match key.as_str() {
                "with" if mode == Mode::Values => {
                    if out.with.is_some() {
                        return Err(duplicate(span, "with"));
                    }
                    out.with = Some(meta.value()?.parse::<syn::Path>()?);
                }
                "rename" => {
                    if out.rename.is_some() {
                        return Err(duplicate(span, "rename"));
                    }
                    out.rename = Some(wire_name(&meta.value()?.parse::<LitStr>()?)?);
                }
                "unit" | "quantity" | "label" => {
                    let slot = match key.as_str() {
                        "unit" => &mut out.unit,
                        "quantity" => &mut out.quantity,
                        _ => &mut out.label,
                    };
                    if slot.is_some() {
                        return Err(duplicate(span, &key));
                    }
                    let lit = meta.value()?.parse::<LitStr>()?;
                    if lit.value().is_empty() {
                        return Err(syn::Error::new(lit.span(), format!("`{key}` is empty")));
                    }
                    *slot = Some(lit.value());
                }
                "range" => {
                    if out.range.is_some() {
                        return Err(duplicate(span, "range"));
                    }
                    let expr = meta.value()?.parse::<Expr>()?;
                    out.range = Some(range_attr(&expr)?);
                }
                "default" => {
                    if out.default.is_some() {
                        return Err(duplicate(span, "default"));
                    }
                    out.default = Some(meta.value()?.parse::<Expr>()?);
                }
                "show_if" => {
                    if out.show_if.is_some() {
                        return Err(duplicate(span, "show_if"));
                    }
                    out.show_if = Some(show_if_attr(&meta.value()?.parse::<LitStr>()?)?);
                }
                "log_scale" => {
                    if out.log_scale.is_some() {
                        return Err(duplicate(span, "log_scale"));
                    }
                    out.log_scale = Some(span);
                }
                "advanced" => {
                    if out.advanced {
                        return Err(duplicate(span, "advanced"));
                    }
                    out.advanced = true;
                }
                "allow_non_finite" => {
                    if out.allow_non_finite.is_some() {
                        return Err(duplicate(span, "allow_non_finite"));
                    }
                    out.allow_non_finite = Some(span);
                }
                "skip" => {
                    if skip_span.is_some() {
                        return Err(duplicate(span, "skip"));
                    }
                    skip_span = Some(span);
                }
                _ => {
                    return Err(meta.error(format!(
                        "unknown `param` attribute; a field takes {FIELD_KEYS}"
                    )))
                }
            }
            Ok(())
        })?;
    }
    if let (Some(skip), Some(_)) = (skip_span, others) {
        let message = match mode {
            Mode::Params => {
                "a `skip` field is not a setting, so it takes no other `param` attribute"
            }
            Mode::Values => "a `skip` field is not a value, so it takes no other `value` attribute",
        };
        return Err(syn::Error::new(skip, message));
    }
    out.skip = skip_span.is_some();
    Ok(out)
}

/// A variant's `#[param(…)]` or `#[value(…)]` attributes: `rename`, `label`
/// and, of a params variant, `good_for`.
pub(crate) fn variant_attrs(attrs: &[Attribute], mode: Mode) -> syn::Result<VariantAttrs> {
    let mut out = VariantAttrs::default();
    let name = mode.attr();
    for attr in attrs.iter().filter(|a| is_mode_attr(a, mode)) {
        attr.parse_nested_meta(|meta| {
            let span = meta.path.span();
            if meta.path.is_ident("rename") {
                if out.rename.is_some() {
                    return Err(duplicate(span, "rename"));
                }
                out.rename = Some(wire_name(&meta.value()?.parse::<LitStr>()?)?);
            } else if meta.path.is_ident("label") {
                if out.label.is_some() {
                    return Err(duplicate(span, "label"));
                }
                let lit = meta.value()?.parse::<LitStr>()?;
                if lit.value().is_empty() {
                    return Err(syn::Error::new(lit.span(), "`label` is empty"));
                }
                out.label = Some(lit.value());
            } else if mode == Mode::Params && meta.path.is_ident("good_for") {
                if out.good_for.is_some() {
                    return Err(duplicate(span, "good_for"));
                }
                let lit = meta.value()?.parse::<LitStr>()?;
                if lit.value().trim().is_empty() {
                    return Err(syn::Error::new(lit.span(), "`good_for` is empty"));
                }
                out.good_for = Some(lit.value());
            } else {
                let keys = match mode {
                    Mode::Params => "`rename`, `label` and `good_for`",
                    Mode::Values => "`rename` and `label`",
                };
                return Err(meta.error(format!(
                    "a variant takes only the `{name}` attributes {keys}"
                )));
            }
            Ok(())
        })?;
    }
    Ok(out)
}

/// Refuses `#[param]` or `#[value]` on the struct or enum itself.
pub(crate) fn no_container_attrs(attrs: &[Attribute], mode: Mode) -> syn::Result<()> {
    match attrs.iter().find(|a| is_mode_attr(a, mode)) {
        Some(attr) => Err(syn::Error::new(
            attr.span(),
            format!(
                "`#[{}]` goes on a field or a variant, not on the type",
                mode.attr()
            ),
        )),
        None => Ok(()),
    }
}

fn wire_name(lit: &LitStr) -> syn::Result<String> {
    let name = lit.value();
    if name.is_empty() {
        return Err(syn::Error::new(lit.span(), "`rename` is empty"));
    }
    Ok(name)
}

/// Whether `text` can be one name of a `show_if` path or its value: not
/// empty, and no whitespace, `.`, `=`, `!` or quote in it.
fn is_condition_word(text: &str) -> bool {
    !text.is_empty()
        && !text
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '.' | '=' | '!' | '"' | '\''))
}

/// `show_if = "a.b"` or `show_if = "a.b == value"`.
fn show_if_attr(lit: &LitStr) -> syn::Result<ShowIfAttr> {
    let text = lit.value();
    let malformed = || {
        syn::Error::new(
            lit.span(),
            format!(
                "`show_if` takes \"field\" (a bool field) or \"field == value\", the field \
                 a sibling's wire name or a dotted path into a sibling struct; got {text:?}"
            ),
        )
    };
    let (field, equals) = match text.split_once("==") {
        Some((field, value)) => (field.trim(), Some(value.trim())),
        None => (text.trim(), None),
    };
    let path: Vec<String> = field
        .split('.')
        .map(|name| name.trim().to_owned())
        .collect();
    if !path.iter().all(|name| is_condition_word(name)) {
        return Err(malformed());
    }
    if equals.is_some_and(|value| !is_condition_word(value)) {
        return Err(malformed());
    }
    Ok(ShowIfAttr {
        span: lit.span(),
        path,
        equals: equals.map(str::to_owned),
    })
}

fn limit_lit(expr: &Expr) -> syn::Result<LimitLit> {
    match expr {
        Expr::Lit(ExprLit {
            lit: Lit::Int(i), ..
        }) => Ok(LimitLit::Int(i.base10_parse::<i128>()?)),
        Expr::Lit(ExprLit {
            lit: Lit::Float(f), ..
        }) => {
            let x = f.base10_parse::<f64>()?;
            if !x.is_finite() {
                return Err(syn::Error::new(f.span(), "a range limit must be finite"));
            }
            Ok(LimitLit::Float(x))
        }
        Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) => match limit_lit(&unary.expr)? {
            LimitLit::Int(i) => Ok(LimitLit::Int(-i)),
            LimitLit::Float(x) => Ok(LimitLit::Float(-x)),
        },
        Expr::Group(group) => limit_lit(&group.expr),
        Expr::Paren(paren) => limit_lit(&paren.expr),
        _ => Err(syn::Error::new(
            expr.span(),
            "a range limit must be a number literal",
        )),
    }
}

fn range_attr(expr: &Expr) -> syn::Result<RangeAttr> {
    let Expr::Range(range) = expr else {
        return Err(syn::Error::new(
            expr.span(),
            "`range` takes a range: `a..=b`, `a..b`, `a..`, `..b` or `..=b`",
        ));
    };
    let start = range.start.as_deref().map(limit_lit).transpose()?;
    let end = range.end.as_deref().map(limit_lit).transpose()?;
    if start.is_none() && end.is_none() {
        return Err(syn::Error::new(
            expr.span(),
            "a range needs a start or an end",
        ));
    }
    let end_inclusive = matches!(range.limits, RangeLimits::Closed(_));
    let float =
        matches!(start, Some(LimitLit::Float(_))) || matches!(end, Some(LimitLit::Float(_)));
    if let (Some(s), Some(e)) = (start, end) {
        let empty = match (s, e) {
            (LimitLit::Int(s), LimitLit::Int(e)) => s > e || (s == e && !end_inclusive),
            _ => s.as_f64() > e.as_f64() || (s.as_f64() == e.as_f64() && !end_inclusive),
        };
        if empty {
            return Err(syn::Error::new(expr.span(), "the range is empty"));
        }
    }
    Ok(RangeAttr {
        span: expr.span(),
        start,
        end,
        end_inclusive,
        float,
    })
}

/// The `///` doc comment, its lines joined with newlines, each without the
/// one space after `///`, and the whole trimmed.
pub(crate) fn docs(attrs: &[Attribute]) -> String {
    let lines: Vec<String> = attrs
        .iter()
        .filter(|a| a.path().is_ident("doc"))
        .filter_map(|a| match &a.meta {
            syn::Meta::NameValue(nv) => match &nv.value {
                Expr::Lit(ExprLit {
                    lit: Lit::Str(s), ..
                }) => Some(s.value()),
                _ => None,
            },
            _ => None,
        })
        .map(|line| line.strip_prefix(' ').unwrap_or(&line).to_owned())
        .collect();
    lines.join("\n").trim().to_owned()
}

/// The label a field or variant has without `label`: its wire name in
/// sentence case, `_` read as a space and the first letter a capital
/// (`spot_window` is "Spot window").
pub(crate) fn sentence_case(wire_name: &str) -> String {
    let words = wire_name.replace('_', " ");
    let mut chars = words.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// Snake case of a Rust type or variant name: `GrownPlane` is
/// `grown_plane`, `HTTPServer` is `http_server`.
pub(crate) fn snake_case(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let mut out = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if c.is_uppercase() {
            if i > 0 {
                let prev = chars[i - 1];
                let next_lower = chars.get(i + 1).is_some_and(|n| n.is_lowercase());
                if prev.is_lowercase()
                    || prev.is_ascii_digit()
                    || (prev.is_uppercase() && next_lower)
                {
                    out.push('_');
                }
            }
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}
