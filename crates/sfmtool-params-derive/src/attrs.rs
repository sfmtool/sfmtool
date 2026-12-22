// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Reading `#[param(…)]` and `///` attributes.

use proc_macro2::Span;
use syn::spanned::Spanned;
use syn::{Attribute, Expr, ExprLit, Lit, LitStr, RangeLimits, UnOp};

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

const FIELD_KEYS: &str =
    "`range`, `unit`, `quantity`, `log_scale`, `advanced`, `allow_non_finite`, `rename` or `skip`";

fn duplicate(span: Span, key: &str) -> syn::Error {
    syn::Error::new(span, format!("`{key}` is given twice"))
}

fn is_param(attr: &Attribute) -> bool {
    attr.path().is_ident("param")
}

/// A field's `#[param(…)]` attributes.
pub(crate) fn field_attrs(attrs: &[Attribute]) -> syn::Result<FieldAttrs> {
    let mut out = FieldAttrs::default();
    let mut skip_span = None;
    let mut others = None;
    for attr in attrs.iter().filter(|a| is_param(a)) {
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
            match key.as_str() {
                "rename" => {
                    if out.rename.is_some() {
                        return Err(duplicate(span, "rename"));
                    }
                    out.rename = Some(wire_name(&meta.value()?.parse::<LitStr>()?)?);
                }
                "unit" | "quantity" => {
                    let slot = if key == "unit" {
                        &mut out.unit
                    } else {
                        &mut out.quantity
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
        return Err(syn::Error::new(
            skip,
            "a `skip` field is not a setting, so it takes no other `param` attribute",
        ));
    }
    out.skip = skip_span.is_some();
    Ok(out)
}

/// A variant's `#[param(rename = "…")]`, the only attribute it takes.
pub(crate) fn variant_rename(attrs: &[Attribute]) -> syn::Result<Option<String>> {
    let mut rename = None;
    for attr in attrs.iter().filter(|a| is_param(a)) {
        attr.parse_nested_meta(|meta| {
            if !meta.path.is_ident("rename") {
                return Err(meta.error("a variant takes only the `param` attribute `rename`"));
            }
            if rename.is_some() {
                return Err(duplicate(meta.path.span(), "rename"));
            }
            rename = Some(wire_name(&meta.value()?.parse::<LitStr>()?)?);
            Ok(())
        })?;
    }
    Ok(rename)
}

/// Refuses `#[param]` on the struct or enum itself.
pub(crate) fn no_container_attrs(attrs: &[Attribute]) -> syn::Result<()> {
    match attrs.iter().find(|a| is_param(a)) {
        Some(attr) => Err(syn::Error::new(
            attr.span(),
            "`#[param]` goes on a field or a variant, not on the type",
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
