// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `#[derive(Params)]` and `#[derive(Values)]`, re-exported by
//! `sfmtool-params`, which documents them.
//!
//! The expansion names the library as `::sfmtool_params` and reaches its
//! helpers through `::sfmtool_params::__private`. Every fault in the input,
//! an unknown or repeated attribute, a range that is not literal or is empty,
//! a generic type, is a compile error at the attribute's span. A fault that
//! depends on the field's type, such as a `range` on a `String`, is a trait
//! bound the expansion states (`NumericField`, `FloatField`), so the compiler
//! reports it at the attribute too.

use proc_macro::TokenStream;
use syn::{parse_macro_input, DeriveInput};

mod attrs;
mod expand;
#[cfg(test)]
mod tests;

/// Implements `sfmtool_params::Params`, `ParamField` and `ValueField` for a
/// struct, or `ParamField` and `ValueField` for an enum. See the re-export in
/// `sfmtool-params`.
#[proc_macro_derive(Params, attributes(param))]
pub fn derive_params(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Implements `sfmtool_params::Values` and `ValueField` for a struct, or
/// `ValueField` for an enum. See the re-export in `sfmtool-params`.
#[proc_macro_derive(Values, attributes(value))]
pub fn derive_values(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand::expand_values(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
