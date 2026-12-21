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
    LimitLit, RangeAttr,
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

pub(crate) fn expand(input: &DeriveInput) -> syn::Result<TokenStream> {
    no_container_attrs(&input.attrs)?;
    if !input.generics.params.is_empty() || input.generics.where_clause.is_some() {
        return Err(syn::Error::new(
            input.generics.span(),
            "`Params` does not support generic types",
        ));
    }
    match &input.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(named) => {
                let fields = read_fields(named.named.iter(), None)?;
                Ok(expand_struct(&input.ident, &fields))
            }
            _ => Err(syn::Error::new(
                input.ident.span(),
                "`Params` needs a struct with named fields",
            )),
        },
        Data::Enum(data) => expand_enum(input, data),
        Data::Union(_) => Err(syn::Error::new(
            input.ident.span(),
            "`Params` does not support unions",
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
) -> syn::Result<Vec<FieldInfo>> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for field in fields {
        let ident = field.ident.clone().expect("named fields have names");
        let attrs = field_attrs(&field.attrs)?;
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
/// its field type and its default.
fn field_tokens(field: &FieldInfo, field_type: TokenStream, default: TokenStream) -> TokenStream {
    let name = &field.name;
    let label = &field.label;
    let doc = &field.doc;
    let show_if = show_if_tokens(field);
    let unit = option_tokens(field.attrs.unit.as_ref().map(|u| quote!(#u)));
    let quantity = option_tokens(field.attrs.quantity.as_ref().map(|q| quote!(#q)));
    let range = range_tokens(field);
    let allow_non_finite = field.attrs.allow_non_finite.is_some();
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

    let schema_fields = settings.iter().map(|f| {
        let member = &f.ident;
        field_tokens(
            f,
            quote!(::sfmtool_params::ParamField::field_type_from(&defaults.#member)),
            quote!(::sfmtool_params::ParamField::to_field_value(&defaults.#member)),
        )
    });
    let to_value = settings.iter().map(|f| {
        let (member, name) = (&f.ident, &f.name);
        quote! {
            map.insert(
                ::std::string::String::from(#name),
                ::sfmtool_params::ParamField::to_field_value(&self.#member),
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
        impl ::sfmtool_params::ParamField for #ident {
            fn field_type() -> ::sfmtool_params::FieldType {
                ::sfmtool_params::FieldType::Struct(<Self as ::sfmtool_params::Params>::schema())
            }

            fn field_type_from(defaults: &Self) -> ::sfmtool_params::FieldType {
                ::sfmtool_params::FieldType::Struct(
                    <Self as ::sfmtool_params::Params>::schema_from(defaults),
                )
            }

            fn to_field_value(&self) -> ::sfmtool_params::__private::JsonValue {
                let mut map = ::sfmtool_params::__private::JsonMap::new();
                #(#to_value)*
                ::sfmtool_params::__private::JsonValue::Object(map)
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

/// One variant, read.
struct VariantInfo {
    ident: Ident,
    name: String,
    label: String,
    doc: String,
    /// `None` for a unit variant.
    fields: Option<Vec<FieldInfo>>,
}

fn expand_enum(input: &DeriveInput, data: &syn::DataEnum) -> syn::Result<TokenStream> {
    if data.variants.is_empty() {
        return Err(syn::Error::new(
            input.ident.span(),
            "`Params` needs an enum with at least one variant",
        ));
    }
    let mut seen = HashSet::new();
    let mut variants = Vec::new();
    for variant in &data.variants {
        let attrs = variant_attrs(&variant.attrs)?;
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
        let fields = match &variant.fields {
            Fields::Unit => None,
            Fields::Named(named) => Some(read_fields(named.named.iter(), Some("kind"))?),
            Fields::Unnamed(_) => return Err(syn::Error::new(
                variant.span(),
                "`Params` takes unit variants and variants with named fields, not tuple variants",
            )),
        };
        variants.push(VariantInfo {
            ident: variant.ident.clone(),
            name,
            label,
            doc: docs(&variant.attrs),
            fields,
        });
    }
    let ident = &input.ident;
    if variants.iter().all(|v| v.fields.is_none()) {
        Ok(expand_unit_enum(ident, &variants))
    } else {
        Ok(expand_tagged(ident, &variants))
    }
}

fn expand_unit_enum(ident: &Ident, variants: &[VariantInfo]) -> TokenStream {
    let names: Vec<&String> = variants.iter().map(|v| &v.name).collect();
    let idents: Vec<&Ident> = variants.iter().map(|v| &v.ident).collect();
    let labels: Vec<&String> = variants.iter().map(|v| &v.label).collect();
    let docs: Vec<&String> = variants.iter().map(|v| &v.doc).collect();
    quote! {
        #[automatically_derived]
        impl ::sfmtool_params::ParamField for #ident {
            fn field_type() -> ::sfmtool_params::FieldType {
                ::sfmtool_params::FieldType::Enum {
                    variants: ::std::vec![#(
                        ::sfmtool_params::Variant {
                            name: #names,
                            label: #labels,
                            doc: #docs,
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
        let (v_ident, v_name, v_label, v_doc) =
            (&variant.ident, &variant.name, &variant.label, &variant.doc);
        let Some(fields) = &variant.fields else {
            schema_variants.push(quote! {
                ::sfmtool_params::Variant {
                    name: #v_name,
                    label: #v_label,
                    doc: #v_doc,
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
        };
        let settings: Vec<&FieldInfo> = fields.iter().filter(|f| !f.attrs.skip).collect();
        let keys: Vec<&String> = settings.iter().map(|f| &f.name).collect();
        let schema_fields = settings.iter().map(|f| {
            let ty = &f.ty;
            let default = variant_field_default(f);
            field_tokens(
                f,
                quote!(<#ty as ::sfmtool_params::ParamField>::field_type()),
                quote!(::sfmtool_params::ParamField::to_field_value(&#default)),
            )
        });
        schema_variants.push(quote! {
            ::sfmtool_params::Variant {
                name: #v_name,
                label: #v_label,
                doc: #v_doc,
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
                        ::sfmtool_params::ParamField::to_field_value(#setting_locals),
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
        impl ::sfmtool_params::ParamField for #ident {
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
