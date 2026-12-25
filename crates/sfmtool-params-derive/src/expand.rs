// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The expansion of `#[derive(Params)]`.

use std::collections::HashSet;

use proc_macro2::{Group, Literal, Span, TokenStream, TokenTree};
use quote::{format_ident, quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Data, DeriveInput, Fields, Ident, Type};

use crate::attrs::{
    docs, field_attrs, no_container_attrs, sentence_case, snake_case, variant_attrs, FieldAttrs,
    LimitLit, Mode, RangeAttr,
};

/// One named field, read.
struct FieldInfo {
    ident: Ident,
    ty: Type,
    name: String,
    label: String,
    doc: String,
    attrs: FieldAttrs,
    /// The Rust type of the sibling a bool-form `show_if` names, which must
    /// be `bool`; `None` when the condition has `==` or a dotted path.
    show_if_bool: Option<Type>,
}

/// `#[derive(Params)]`.
pub(crate) fn expand(input: &DeriveInput) -> syn::Result<TokenStream> {
    expand_mode(input, Mode::Params)
}

/// `#[derive(Values)]`.
pub(crate) fn expand_values(input: &DeriveInput) -> syn::Result<TokenStream> {
    expand_mode(input, Mode::Values)
}

fn derive_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Params => "Params",
        Mode::Values => "Values",
    }
}

fn expand_mode(input: &DeriveInput, mode: Mode) -> syn::Result<TokenStream> {
    no_container_attrs(&input.attrs, mode)?;
    let name = derive_name(mode);
    if !input.generics.params.is_empty() || input.generics.where_clause.is_some() {
        return Err(syn::Error::new(
            input.generics.span(),
            format!("`{name}` does not support generic types"),
        ));
    }
    match &input.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(named) => {
                let fields = read_fields(named.named.iter(), None, mode)?;
                Ok(match mode {
                    Mode::Params => expand_struct(&input.ident, &fields),
                    Mode::Values => expand_values_struct(&input.ident, &fields),
                })
            }
            _ => Err(syn::Error::new(
                input.ident.span(),
                format!("`{name}` needs a struct with named fields"),
            )),
        },
        Data::Enum(data) => expand_enum(input, data, mode),
        Data::Union(_) => Err(syn::Error::new(
            input.ident.span(),
            format!("`{name}` does not support unions"),
        )),
    }
}

fn unraw(ident: &Ident) -> String {
    let s = ident.to_string();
    s.strip_prefix("r#").map(str::to_owned).unwrap_or(s)
}

/// Reads the fields, refusing two with one wire name, in a tagged variant
/// one named `kind`, and a `show_if` whose first name is not another field
/// of the same struct or variant.
fn read_fields<'a>(
    fields: impl Iterator<Item = &'a syn::Field>,
    reserved: Option<&str>,
    mode: Mode,
) -> syn::Result<Vec<FieldInfo>> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for field in fields {
        let ident = field.ident.clone().expect("named fields have names");
        let attrs = field_attrs(&field.attrs, mode)?;
        let name = attrs.rename.clone().unwrap_or_else(|| unraw(&ident));
        if !attrs.skip {
            if Some(name.as_str()) == reserved {
                return Err(syn::Error::new(
                    field.span(),
                    "a tagged variant's field cannot be named `kind`, which names the variant",
                ));
            }
            if !seen.insert(name.clone()) {
                return Err(syn::Error::new(
                    field.span(),
                    format!("two fields have the wire name `{name}`"),
                ));
            }
            if let (Some(default), None) = (&attrs.default, reserved) {
                return Err(syn::Error::new(
                    default.span(),
                    "a struct's field takes its default from the struct's `Default`; \
                     `default` is for a tagged variant's field",
                ));
            }
        }
        let label = attrs.label.clone().unwrap_or_else(|| sentence_case(&name));
        out.push(FieldInfo {
            ident,
            ty: field.ty.clone(),
            name,
            label,
            doc: docs(&field.attrs),
            attrs,
            show_if_bool: None,
        });
    }
    for i in 0..out.len() {
        let Some(show_if) = &out[i].attrs.show_if else {
            continue;
        };
        let first = &show_if.path[0];
        if *first == out[i].name {
            return Err(syn::Error::new(
                show_if.span,
                "`show_if` names the field it is on; it must name another field",
            ));
        }
        let Some(sibling) = out.iter().find(|f| !f.attrs.skip && f.name == *first) else {
            return Err(syn::Error::new(
                show_if.span,
                format!(
                    "`show_if` names `{first}`, which is not a field of this struct or variant"
                ),
            ));
        };
        let bool_ty =
            (show_if.path.len() == 1 && show_if.equals.is_none()).then(|| sibling.ty.clone());
        out[i].show_if_bool = bool_ty;
    }
    Ok(out)
}

fn limit_tokens(limit: LimitLit, range: &RangeAttr, ty: &Type) -> TokenStream {
    let span = range.span;
    match (range.float, limit) {
        (true, l) => {
            let x = Literal::f64_suffixed(match l {
                LimitLit::Int(i) => i as f64,
                LimitLit::Float(x) => x,
            });
            quote_spanned!(span=> ::sfmtool_params::__private::float_limit::<#ty>(#x))
        }
        (false, LimitLit::Int(i)) => {
            let i = Literal::i128_suffixed(i);
            quote_spanned!(span=> ::sfmtool_params::__private::int_limit::<#ty>(#i))
        }
        (false, LimitLit::Float(_)) => unreachable!("a float limit makes the range float"),
    }
}

/// A compile-time assertion per range limit that the field's Rust type can
/// hold it, since a limit beyond the type is a mistake in the struct: no
/// value of the field could reach it.
fn limit_checks(field: &FieldInfo, range: &RangeAttr) -> TokenStream {
    let ty = &field.ty;
    let type_name = quote!(#ty).to_string().replace(' ', "");
    let span = range.span;
    let mut out = TokenStream::new();
    for limit in [range.start, range.end].into_iter().flatten() {
        let (fits, written) = match limit {
            LimitLit::Int(i) => {
                let lit = Literal::i128_suffixed(i);
                (
                    quote_spanned!(span=> ::sfmtool_params::__private::int_limit_fits::<#ty>(#lit)),
                    i.to_string(),
                )
            }
            LimitLit::Float(x) => {
                let lit = Literal::f64_suffixed(x);
                (
                    quote_spanned!(span=> ::sfmtool_params::__private::float_limit_fits::<#ty>(#lit)),
                    format!("{x:?}"),
                )
            }
        };
        let message = format!(
            "the `range` limit {written} of field `{}` is outside the values of its type `{type_name}`",
            field.name
        );
        out.extend(quote_spanned!(span=> const _: () = ::core::assert!(#fits, #message);));
    }
    out
}

fn option_tokens(value: Option<TokenStream>) -> TokenStream {
    match value {
        Some(v) => quote!(::core::option::Option::Some(#v)),
        None => quote!(::core::option::Option::None),
    }
}

fn range_tokens(field: &FieldInfo) -> TokenStream {
    option_tokens(field.attrs.range.as_ref().map(|range| {
        let start = option_tokens(range.start.map(|l| limit_tokens(l, range, &field.ty)));
        let end = option_tokens(range.end.map(|l| limit_tokens(l, range, &field.ty)));
        let end_inclusive = range.end_inclusive;
        quote! {
            ::sfmtool_params::Range {
                start: #start,
                end: #end,
                end_inclusive: #end_inclusive,
            }
        }
    }))
}

fn constraints_tokens(field: &FieldInfo) -> TokenStream {
    let range = range_tokens(field);
    let allow_non_finite = field.attrs.allow_non_finite.is_some();
    quote! {
        ::sfmtool_params::Constraints {
            range: #range,
            allow_non_finite: #allow_non_finite,
        }
    }
}

/// The compile-time checks that an attribute fits the field's Rust type.
fn type_checks(field: &FieldInfo) -> TokenStream {
    let ty = &field.ty;
    let mut out = TokenStream::new();
    if let Some(range) = &field.attrs.range {
        out.extend(limit_checks(field, range));
    }
    if let Some(span) = field.attrs.log_scale {
        out.extend(quote_spanned!(span=> ::sfmtool_params::__private::require_numeric::<#ty>();));
    }
    if let Some(span) = field.attrs.allow_non_finite {
        out.extend(quote_spanned!(span=> ::sfmtool_params::__private::require_float::<#ty>();));
    }
    if let (Some(show_if), Some(sibling)) = (&field.attrs.show_if, &field.show_if_bool) {
        // The sibling's type at the condition's span, so a sibling that is
        // not a bool is reported at the `show_if` rather than at its type.
        let span = show_if.span;
        let sibling = respan(quote!(#sibling), span);
        out.extend(quote_spanned!(span=> ::sfmtool_params::__private::require_bool::<#sibling>();));
    }
    out
}

/// `tokens` with every token at `span`.
fn respan(tokens: TokenStream, span: Span) -> TokenStream {
    tokens
        .into_iter()
        .map(|token| match token {
            TokenTree::Group(group) => {
                let mut out = Group::new(group.delimiter(), respan(group.stream(), span));
                out.set_span(span);
                TokenTree::Group(out)
            }
            mut other => {
                other.set_span(span);
                other
            }
        })
        .collect()
}

fn show_if_tokens(field: &FieldInfo) -> TokenStream {
    option_tokens(field.attrs.show_if.as_ref().map(|show_if| {
        let path = &show_if.path;
        let equals = option_tokens(show_if.equals.as_ref().map(|v| quote!(#v)));
        quote! {
            ::sfmtool_params::ShowIf {
                field: &[#(#path),*],
                equals: #equals,
            }
        }
    }))
}

/// The `Field` of the schema, with `field_type` and `default` the tokens of
/// its field type and its default. A value field's floats may be non-finite.
fn field_tokens(
    field: &FieldInfo,
    field_type: TokenStream,
    default: TokenStream,
    mode: Mode,
) -> TokenStream {
    let name = &field.name;
    let label = &field.label;
    let doc = &field.doc;
    let show_if = show_if_tokens(field);
    let unit = option_tokens(field.attrs.unit.as_ref().map(|u| quote!(#u)));
    let quantity = option_tokens(field.attrs.quantity.as_ref().map(|q| quote!(#q)));
    let range = range_tokens(field);
    let allow_non_finite = mode == Mode::Values || field.attrs.allow_non_finite.is_some();
    let log_scale = field.attrs.log_scale.is_some();
    let advanced = field.attrs.advanced;
    let checks = type_checks(field);
    quote! {
        {
            #checks
            ::sfmtool_params::Field {
                name: #name,
                label: #label,
                doc: #doc,
                field_type: #field_type,
                default: #default,
                unit: #unit,
                quantity: #quantity,
                range: #range,
                allow_non_finite: #allow_non_finite,
                log_scale: #log_scale,
                advanced: #advanced,
                show_if: #show_if,
            }
        }
    }
}

fn expand_struct(ident: &Ident, fields: &[FieldInfo]) -> TokenStream {
    let settings: Vec<&FieldInfo> = fields.iter().filter(|f| !f.attrs.skip).collect();
    let names: Vec<&String> = settings.iter().map(|f| &f.name).collect();
    let has_kind_field = settings.iter().any(|f| f.name == "kind");
    let has_index_field = settings.iter().any(|f| f.name == "index");

    let schema_fields = settings.iter().map(|f| {
        let member = &f.ident;
        field_tokens(
            f,
            quote!(::sfmtool_params::ParamField::field_type_from(&defaults.#member)),
            quote!(::sfmtool_params::ValueField::to_field_value(&defaults.#member)),
            Mode::Params,
        )
    });
    let to_value = settings.iter().map(|f| {
        let (member, name) = (&f.ident, &f.name);
        quote! {
            map.insert(
                ::std::string::String::from(#name),
                ::sfmtool_params::ValueField::to_field_value(&self.#member),
            );
        }
    });
    let update_arms = settings.iter().map(|f| {
        let (member, name) = (&f.ident, &f.name);
        quote! {
            #name => ::sfmtool_params::ParamField::update_from_field_value(
                &mut self.#member, item, &path.key(#name),
            )?,
        }
    });
    let checks = settings.iter().map(|f| {
        let (member, name) = (&f.ident, &f.name);
        let constraints = constraints_tokens(f);
        quote! {
            ::sfmtool_params::ParamField::check_field(&self.#member, &#constraints, &path.key(#name))?;
        }
    });

    quote! {
        #[automatically_derived]
        impl ::sfmtool_params::ValueField for #ident {
            const IS_STRUCT: bool = true;
            const HAS_KIND_FIELD: bool = #has_kind_field;
            const HAS_INDEX_FIELD: bool = #has_index_field;

            fn field_type() -> ::sfmtool_params::FieldType {
                ::sfmtool_params::FieldType::Struct(<Self as ::sfmtool_params::Params>::schema())
            }

            fn to_field_value(&self) -> ::sfmtool_params::__private::JsonValue {
                let mut map = ::sfmtool_params::__private::JsonMap::new();
                #(#to_value)*
                ::sfmtool_params::__private::JsonValue::Object(map)
            }
        }

        #[automatically_derived]
        impl ::sfmtool_params::ParamField for #ident {
            fn field_type_from(defaults: &Self) -> ::sfmtool_params::FieldType {
                ::sfmtool_params::FieldType::Struct(
                    <Self as ::sfmtool_params::Params>::schema_from(defaults),
                )
            }

            fn from_field_value(
                value: &::sfmtool_params::__private::JsonValue,
                path: &::sfmtool_params::ParamPath,
            ) -> ::core::result::Result<Self, ::sfmtool_params::ParamsError> {
                let mut out = <Self as ::core::default::Default>::default();
                ::sfmtool_params::ParamField::update_from_field_value(&mut out, value, path)?;
                ::core::result::Result::Ok(out)
            }

            fn update_from_field_value(
                &mut self,
                value: &::sfmtool_params::__private::JsonValue,
                path: &::sfmtool_params::ParamPath,
            ) -> ::core::result::Result<(), ::sfmtool_params::ParamsError> {
                let map = ::sfmtool_params::__private::object(value, path)?;
                for (key, item) in map {
                    let _ = item;
                    match key.as_str() {
                        #(#update_arms)*
                        _ => {
                            return ::core::result::Result::Err(
                                ::sfmtool_params::__private::unknown_key(path, key, &[#(#names),*]),
                            )
                        }
                    }
                }
                ::core::result::Result::Ok(())
            }

            fn check_field(
                &self,
                _constraints: &::sfmtool_params::Constraints,
                path: &::sfmtool_params::ParamPath,
            ) -> ::core::result::Result<(), ::sfmtool_params::ParamsError> {
                let _ = path;
                #(#checks)*
                ::core::result::Result::Ok(())
            }
        }

        #[automatically_derived]
        impl ::sfmtool_params::Params for #ident {
            fn schema_from(defaults: &Self) -> ::sfmtool_params::Schema {
                let _ = defaults;
                ::sfmtool_params::Schema {
                    fields: ::std::vec![#(#schema_fields),*],
                }
            }
        }
    }
}

/// A value field's field type, read from its Rust type or, with `with`,
/// from the type its function returns.
fn value_field_type(field: &FieldInfo) -> TokenStream {
    let ty = &field.ty;
    match &field.attrs.with {
        Some(with) => quote! {
            ::sfmtool_params::__private::field_type_of_return::<#ty, _>(#with)
        },
        None => quote!(<#ty as ::sfmtool_params::ValueField>::field_type()),
    }
}

/// A value field's JSON value, from `access`, a reference to the field.
fn value_field_value(field: &FieldInfo, access: TokenStream) -> TokenStream {
    match &field.attrs.with {
        Some(with) => quote! {
            ::sfmtool_params::ValueField::to_field_value(&(#with)(#access))
        },
        None => quote!(::sfmtool_params::ValueField::to_field_value(#access)),
    }
}

fn expand_values_struct(ident: &Ident, fields: &[FieldInfo]) -> TokenStream {
    let values: Vec<&FieldInfo> = fields.iter().filter(|f| !f.attrs.skip).collect();
    let has_kind_field = values.iter().any(|f| f.name == "kind");
    let has_index_field = values.iter().any(|f| f.name == "index");
    let schema_fields = values.iter().map(|f| {
        field_tokens(
            f,
            value_field_type(f),
            quote!(::sfmtool_params::__private::JsonValue::Null),
            Mode::Values,
        )
    });
    let to_value = values.iter().map(|f| {
        let (member, name) = (&f.ident, &f.name);
        let value = value_field_value(f, quote!(&self.#member));
        quote! {
            map.insert(::std::string::String::from(#name), #value);
        }
    });
    quote! {
        #[automatically_derived]
        impl ::sfmtool_params::ValueField for #ident {
            const IS_STRUCT: bool = true;
            const HAS_KIND_FIELD: bool = #has_kind_field;
            const HAS_INDEX_FIELD: bool = #has_index_field;

            fn field_type() -> ::sfmtool_params::FieldType {
                ::sfmtool_params::FieldType::Struct(<Self as ::sfmtool_params::Values>::schema())
            }

            fn to_field_value(&self) -> ::sfmtool_params::__private::JsonValue {
                let mut map = ::sfmtool_params::__private::JsonMap::new();
                #(#to_value)*
                ::sfmtool_params::__private::JsonValue::Object(map)
            }
        }

        #[automatically_derived]
        impl ::sfmtool_params::Values for #ident {
            fn schema() -> ::sfmtool_params::Schema {
                ::sfmtool_params::Schema {
                    fields: ::std::vec![#(#schema_fields),*],
                }
            }
        }
    }
}

/// What a variant carries.
enum VariantShape {
    /// Nothing.
    Unit,
    /// Named fields.
    Named(Vec<FieldInfo>),
    /// One unnamed field, which only a values enum takes.
    Newtype(Type),
}

/// One variant, read.
struct VariantInfo {
    ident: Ident,
    name: String,
    label: String,
    doc: String,
    good_for: String,
    shape: VariantShape,
}

fn expand_enum(input: &DeriveInput, data: &syn::DataEnum, mode: Mode) -> syn::Result<TokenStream> {
    if data.variants.is_empty() {
        return Err(syn::Error::new(
            input.ident.span(),
            format!(
                "`{}` needs an enum with at least one variant",
                derive_name(mode)
            ),
        ));
    }
    let mut seen = HashSet::new();
    let mut variants = Vec::new();
    for variant in &data.variants {
        let attrs = variant_attrs(&variant.attrs, mode)?;
        let name = attrs
            .rename
            .unwrap_or_else(|| snake_case(&unraw(&variant.ident)));
        let label = attrs.label.unwrap_or_else(|| sentence_case(&name));
        if !seen.insert(name.clone()) {
            return Err(syn::Error::new(
                variant.span(),
                format!("two variants have the wire name `{name}`"),
            ));
        }
        let shape = match &variant.fields {
            Fields::Unit => VariantShape::Unit,
            Fields::Named(named) => {
                VariantShape::Named(read_fields(named.named.iter(), Some("kind"), mode)?)
            }
            Fields::Unnamed(unnamed) if mode == Mode::Values && unnamed.unnamed.len() == 1 => {
                VariantShape::Newtype(unnamed.unnamed[0].ty.clone())
            }
            Fields::Unnamed(_) => {
                return Err(syn::Error::new(
                    variant.span(),
                    match mode {
                        Mode::Params => {
                            "`Params` takes unit variants and variants with named fields, not \
                             tuple variants"
                        }
                        Mode::Values => {
                            "`Values` takes unit variants, variants with named fields and \
                             variants with one unnamed field"
                        }
                    },
                ))
            }
        };
        let has_settings =
            matches!(&shape, VariantShape::Named(fields) if fields.iter().any(|f| !f.attrs.skip));
        if mode == Mode::Params && has_settings && attrs.good_for.is_none() {
            return Err(syn::Error::new(
                variant.ident.span(),
                format!(
                    "variant `{}` has settings of its own, so it needs `#[param(good_for = \"…\")]`: \
                     what it is best at, when it does poorly and what it costs, for a reader \
                     choosing between the variants",
                    variant.ident
                ),
            ));
        }
        variants.push(VariantInfo {
            ident: variant.ident.clone(),
            name,
            label,
            doc: docs(&variant.attrs),
            good_for: attrs.good_for.unwrap_or_default(),
            shape,
        });
    }
    let ident = &input.ident;
    let unit = variants
        .iter()
        .all(|v| matches!(v.shape, VariantShape::Unit));
    Ok(match (unit, mode) {
        (true, Mode::Params) => {
            let mut out = expand_unit_enum_value(ident, &variants);
            out.extend(expand_unit_enum_param(ident, &variants));
            out
        }
        (true, Mode::Values) => expand_unit_enum_value(ident, &variants),
        (false, Mode::Params) => expand_tagged(ident, &variants),
        (false, Mode::Values) => expand_values_tagged(ident, &variants),
    })
}

/// A unit enum's `ValueField`: its field type and its JSON value.
fn expand_unit_enum_value(ident: &Ident, variants: &[VariantInfo]) -> TokenStream {
    let names: Vec<&String> = variants.iter().map(|v| &v.name).collect();
    let idents: Vec<&Ident> = variants.iter().map(|v| &v.ident).collect();
    let labels: Vec<&String> = variants.iter().map(|v| &v.label).collect();
    let docs: Vec<&String> = variants.iter().map(|v| &v.doc).collect();
    let good_for: Vec<&String> = variants.iter().map(|v| &v.good_for).collect();
    quote! {
        #[automatically_derived]
        impl ::sfmtool_params::ValueField for #ident {
            fn field_type() -> ::sfmtool_params::FieldType {
                ::sfmtool_params::FieldType::Enum {
                    variants: ::std::vec![#(
                        ::sfmtool_params::Variant {
                            name: #names,
                            label: #labels,
                            doc: #docs,
                            good_for: #good_for,
                            fields: ::sfmtool_params::Schema::default(),
                        }
                    ),*],
                }
            }

            fn to_field_value(&self) -> ::sfmtool_params::__private::JsonValue {
                let name = match self {
                    #(Self::#idents => #names,)*
                };
                ::sfmtool_params::__private::JsonValue::String(::std::string::String::from(name))
            }
        }
    }
}

/// A unit enum's `ParamField`: reading its name back.
fn expand_unit_enum_param(ident: &Ident, variants: &[VariantInfo]) -> TokenStream {
    let names: Vec<&String> = variants.iter().map(|v| &v.name).collect();
    let idents: Vec<&Ident> = variants.iter().map(|v| &v.ident).collect();
    quote! {
        #[automatically_derived]
        impl ::sfmtool_params::ParamField for #ident {
            fn from_field_value(
                value: &::sfmtool_params::__private::JsonValue,
                path: &::sfmtool_params::ParamPath,
            ) -> ::core::result::Result<Self, ::sfmtool_params::ParamsError> {
                const VALID: &[&str] = &[#(#names),*];
                match ::sfmtool_params::__private::unit_variant(value, path, VALID)? {
                    #(#names => ::core::result::Result::Ok(Self::#idents),)*
                    other => ::core::result::Result::Err(
                        ::sfmtool_params::__private::unknown_variant(path, other, VALID),
                    ),
                }
            }

            fn check_field(
                &self,
                _constraints: &::sfmtool_params::Constraints,
                _path: &::sfmtool_params::ParamPath,
            ) -> ::core::result::Result<(), ::sfmtool_params::ParamsError> {
                ::core::result::Result::Ok(())
            }
        }
    }
}

/// The default of a tagged variant's field, a value of its Rust type: its
/// `default = <expr>`, or else its Rust type's `Default`, since Rust gives a
/// variant no default of its own. `variant_field_default` states that bound
/// with a message that says why.
fn variant_field_default(field: &FieldInfo) -> TokenStream {
    let ty = &field.ty;
    match &field.attrs.default {
        Some(expr) => {
            let span = expr.span();
            quote_spanned!(span=> { let default: #ty = #expr; default })
        }
        None => {
            let span = ty.span();
            quote_spanned!(span=> ::sfmtool_params::__private::variant_field_default::<#ty>())
        }
    }
}

fn expand_tagged(ident: &Ident, variants: &[VariantInfo]) -> TokenStream {
    let names: Vec<&String> = variants.iter().map(|v| &v.name).collect();
    let mut schema_variants = Vec::new();
    let mut to_arms = Vec::new();
    let mut from_arms = Vec::new();
    let mut check_arms = Vec::new();
    for variant in variants {
        let (v_ident, v_name, v_label, v_doc, v_good_for) = (
            &variant.ident,
            &variant.name,
            &variant.label,
            &variant.doc,
            &variant.good_for,
        );
        let fields = match &variant.shape {
            VariantShape::Named(fields) => fields,
            VariantShape::Unit | VariantShape::Newtype(_) => {
                schema_variants.push(quote! {
                    ::sfmtool_params::Variant {
                        name: #v_name,
                        label: #v_label,
                        doc: #v_doc,
                        good_for: #v_good_for,
                        fields: ::sfmtool_params::Schema::default(),
                    }
                });
                to_arms.push(quote!(Self::#v_ident => {
                map.insert(
                    ::std::string::String::from("kind"),
                    ::sfmtool_params::__private::JsonValue::String(::std::string::String::from(#v_name)),
                );
            }));
                from_arms.push(quote!(#v_name => {
                    ::sfmtool_params::__private::refuse_unknown_keys(map, path, &["kind"])?;
                    ::core::result::Result::Ok(Self::#v_ident)
                }));
                check_arms.push(quote!(Self::#v_ident => {}));
                continue;
            }
        };
        let settings: Vec<&FieldInfo> = fields.iter().filter(|f| !f.attrs.skip).collect();
        let keys: Vec<&String> = settings.iter().map(|f| &f.name).collect();
        let schema_fields = settings.iter().map(|f| {
            let ty = &f.ty;
            let default = variant_field_default(f);
            field_tokens(
                f,
                quote!(<#ty as ::sfmtool_params::ValueField>::field_type()),
                quote!(::sfmtool_params::ValueField::to_field_value(&#default)),
                Mode::Params,
            )
        });
        schema_variants.push(quote! {
            ::sfmtool_params::Variant {
                name: #v_name,
                label: #v_label,
                doc: #v_doc,
                good_for: #v_good_for,
                fields: ::sfmtool_params::Schema {
                    fields: ::std::vec![#(#schema_fields),*],
                },
            }
        });

        // Bind each field to a local of its own, so a field's name cannot
        // shadow anything the arm uses.
        let locals: Vec<Ident> = (0..fields.len())
            .map(|i| format_ident!("field_{}", i))
            .collect();
        let setting_locals: Vec<&Ident> = fields
            .iter()
            .zip(&locals)
            .filter(|(f, _)| !f.attrs.skip)
            .map(|(_, l)| l)
            .collect();
        let setting_members: Vec<&Ident> = settings.iter().map(|f| &f.ident).collect();

        to_arms.push(quote! {
            Self::#v_ident { #(#setting_members: #setting_locals,)* .. } => {
                map.insert(
                    ::std::string::String::from("kind"),
                    ::sfmtool_params::__private::JsonValue::String(::std::string::String::from(#v_name)),
                );
                #(
                    map.insert(
                        ::std::string::String::from(#keys),
                        ::sfmtool_params::ValueField::to_field_value(#setting_locals),
                    );
                )*
            }
        });

        let inits = fields.iter().map(|f| {
            let (member, name, ty) = (&f.ident, &f.name, &f.ty);
            let default = variant_field_default(f);
            if f.attrs.skip {
                quote!(#member: ::core::default::Default::default(),)
            } else {
                quote! {
                    #member: match map.get(#name) {
                        ::core::option::Option::Some(item) => {
                            <#ty as ::sfmtool_params::ParamField>::from_field_value(
                                item,
                                &path.key(#name),
                            )?
                        }
                        ::core::option::Option::None => #default,
                    },
                }
            }
        });
        from_arms.push(quote!(#v_name => {
            ::sfmtool_params::__private::refuse_unknown_keys(map, path, &["kind", #(#keys),*])?;
            ::core::result::Result::Ok(Self::#v_ident { #(#inits)* })
        }));

        let checks = settings.iter().zip(&setting_locals).map(|(f, local)| {
            let name = &f.name;
            let constraints = constraints_tokens(f);
            quote! {
                ::sfmtool_params::ParamField::check_field(#local, &#constraints, &path.key(#name))?;
            }
        });
        check_arms.push(quote! {
            Self::#v_ident { #(#setting_members: #setting_locals,)* .. } => { #(#checks)* }
        });
    }

    quote! {
        #[automatically_derived]
        impl ::sfmtool_params::ValueField for #ident {
            fn field_type() -> ::sfmtool_params::FieldType {
                ::sfmtool_params::FieldType::TaggedVariant {
                    variants: ::std::vec![#(#schema_variants),*],
                }
            }

            fn to_field_value(&self) -> ::sfmtool_params::__private::JsonValue {
                let mut map = ::sfmtool_params::__private::JsonMap::new();
                match self {
                    #(#to_arms)*
                }
                ::sfmtool_params::__private::JsonValue::Object(map)
            }
        }

        #[automatically_derived]
        impl ::sfmtool_params::ParamField for #ident {
            fn from_field_value(
                value: &::sfmtool_params::__private::JsonValue,
                path: &::sfmtool_params::ParamPath,
            ) -> ::core::result::Result<Self, ::sfmtool_params::ParamsError> {
                const VALID: &[&str] = &[#(#names),*];
                let map = ::sfmtool_params::__private::object(value, path)?;
                match ::sfmtool_params::__private::kind(map, path, VALID)? {
                    #(#from_arms)*
                    other => ::core::result::Result::Err(
                        ::sfmtool_params::__private::unknown_variant(&path.key("kind"), other, VALID),
                    ),
                }
            }

            fn check_field(
                &self,
                _constraints: &::sfmtool_params::Constraints,
                path: &::sfmtool_params::ParamPath,
            ) -> ::core::result::Result<(), ::sfmtool_params::ParamsError> {
                let _ = path;
                match self {
                    #(#check_arms)*
                }
                ::core::result::Result::Ok(())
            }
        }
    }
}

/// A values enum with a variant that carries data: a tagged variant, its
/// variants with named fields written as a params tagged variant's are, and
/// a variant with one unnamed field taking that field's struct fields, or a
/// field `value` where it is not a struct. The macro does not see that
/// struct's fields, so a const assertion refuses one with a field `kind`,
/// which would overwrite the tag.
fn expand_values_tagged(ident: &Ident, variants: &[VariantInfo]) -> TokenStream {
    let mut schema_variants = Vec::new();
    let mut to_arms = Vec::new();
    let mut kind_checks = TokenStream::new();
    for variant in variants {
        let (v_ident, v_name, v_label, v_doc, v_good_for) = (
            &variant.ident,
            &variant.name,
            &variant.label,
            &variant.doc,
            &variant.good_for,
        );
        let kind = quote! {
            map.insert(
                ::std::string::String::from("kind"),
                ::sfmtool_params::__private::JsonValue::String(::std::string::String::from(#v_name)),
            );
        };
        match &variant.shape {
            VariantShape::Unit => {
                schema_variants.push(quote! {
                    ::sfmtool_params::Variant {
                        name: #v_name,
                        label: #v_label,
                        doc: #v_doc,
                        good_for: #v_good_for,
                        fields: ::sfmtool_params::Schema::default(),
                    }
                });
                to_arms.push(quote!(Self::#v_ident => { #kind }));
            }
            VariantShape::Newtype(ty) => {
                let message = format!(
                    "the struct in variant `{v_ident}` has a field named `kind`, which would overwrite the variant's `kind` tag"
                );
                kind_checks.extend(quote_spanned! {ty.span()=>
                    const _: () = ::core::assert!(
                        !<#ty as ::sfmtool_params::ValueField>::HAS_KIND_FIELD,
                        #message
                    );
                });
                schema_variants.push(quote! {
                    ::sfmtool_params::Variant {
                        name: #v_name,
                        label: #v_label,
                        doc: #v_doc,
                        good_for: #v_good_for,
                        fields: ::sfmtool_params::__private::newtype_fields::<#ty>(),
                    }
                });
                to_arms.push(quote! {
                    Self::#v_ident(inner) => {
                        ::sfmtool_params::__private::newtype_value::<#ty>(&mut map, #v_name, inner);
                    }
                });
            }
            VariantShape::Named(fields) => {
                let values: Vec<&FieldInfo> = fields.iter().filter(|f| !f.attrs.skip).collect();
                let schema_fields = values.iter().map(|f| {
                    field_tokens(
                        f,
                        value_field_type(f),
                        quote!(::sfmtool_params::__private::JsonValue::Null),
                        Mode::Values,
                    )
                });
                schema_variants.push(quote! {
                    ::sfmtool_params::Variant {
                        name: #v_name,
                        label: #v_label,
                        doc: #v_doc,
                        good_for: #v_good_for,
                        fields: ::sfmtool_params::Schema {
                            fields: ::std::vec![#(#schema_fields),*],
                        },
                    }
                });
                let locals: Vec<Ident> = (0..values.len())
                    .map(|i| format_ident!("field_{}", i))
                    .collect();
                let members: Vec<&Ident> = values.iter().map(|f| &f.ident).collect();
                let inserts = values.iter().zip(&locals).map(|(f, local)| {
                    let name = &f.name;
                    let value = value_field_value(f, quote!(#local));
                    quote!(map.insert(::std::string::String::from(#name), #value);)
                });
                to_arms.push(quote! {
                    Self::#v_ident { #(#members: #locals,)* .. } => {
                        #kind
                        #(#inserts)*
                    }
                });
            }
        }
    }
    quote! {
        #kind_checks

        #[automatically_derived]
        impl ::sfmtool_params::ValueField for #ident {
            fn field_type() -> ::sfmtool_params::FieldType {
                ::sfmtool_params::FieldType::TaggedVariant {
                    variants: ::std::vec![#(#schema_variants),*],
                }
            }

            fn to_field_value(&self) -> ::sfmtool_params::__private::JsonValue {
                let mut map = ::sfmtool_params::__private::JsonMap::new();
                match self {
                    #(#to_arms)*
                }
                ::sfmtool_params::__private::JsonValue::Object(map)
            }
        }
    }
}
