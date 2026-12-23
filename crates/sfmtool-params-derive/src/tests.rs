// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The derive's compile errors, read from `expand` directly: a bad
//! attribute is an error with a message, never a panic. The errors that
//! depend on a field's type (a `range` on a `String`) are trait bounds the
//! expansion states, which only the compiler can report.

use syn::{parse_quote, DeriveInput};

use crate::attrs::{sentence_case, snake_case};
use crate::expand::{expand, expand_values};

fn error_of(input: DeriveInput) -> String {
    match expand(&input) {
        Ok(_) => panic!("expected a compile error"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_well_formed_struct_expands() {
    let input: DeriveInput = parse_quote! {
        struct S {
            /// Doc.
            #[param(range = -1.0..=1.0, unit = "px", quantity = "shift", log_scale, advanced, allow_non_finite)]
            a: f64,
            #[param(range = 1.., rename = "bee")]
            b: u32,
            #[param(range = ..10)]
            c: i32,
            #[param(skip)]
            d: u8,
            #[param(label = "Enabled?")]
            e: bool,
            #[param(show_if = "e")]
            f: u8,
            inner: Inner,
            #[param(show_if = " inner . h == x_1 ")]
            g: u8,
        }
    };
    if let Err(e) = expand(&input) {
        panic!("{e}");
    }
    let input: DeriveInput = parse_quote! {
        enum E {
            #[param(label = "First", rename = "one")]
            A,
            #[param(good_for = "Soft edges.")]
            B {
                on: bool,
                #[param(show_if = "on", default = 1.5)]
                x: f64,
            },
        }
    };
    if let Err(e) = expand(&input) {
        panic!("{e}");
    }
}

#[test]
fn bad_attributes_are_compile_errors() {
    let cases: Vec<(DeriveInput, &str)> = vec![
        (
            parse_quote!(
                struct S {
                    #[param(colour = "red")]
                    a: f64,
                }
            ),
            "unknown `param` attribute",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(unit = "px", unit = "deg")]
                    a: f64,
                }
            ),
            "`unit` is given twice",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(advanced)]
                    #[param(advanced)]
                    a: f64,
                }
            ),
            "`advanced` is given twice",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(range = 5)]
                    a: f64,
                }
            ),
            "`range` takes a range",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(range = ..)]
                    a: f64,
                }
            ),
            "a range needs a start or an end",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(range = 2..=1)]
                    a: u32,
                }
            ),
            "the range is empty",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(range = 1.0..1.0)]
                    a: f64,
                }
            ),
            "the range is empty",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(range = 0..LIMIT)]
                    a: u32,
                }
            ),
            "a range limit must be a number literal",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(range = 0.0..1e999)]
                    a: f64,
                }
            ),
            "a range limit must be finite",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(skip, advanced)]
                    a: f64,
                }
            ),
            "a `skip` field is not a setting",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(rename = "")]
                    a: f64,
                }
            ),
            "`rename` is empty",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(unit = "")]
                    a: f64,
                }
            ),
            "`unit` is empty",
        ),
        (
            parse_quote!(
                struct S {
                    a: f64,
                    #[param(rename = "a")]
                    b: f64,
                }
            ),
            "two fields have the wire name `a`",
        ),
        (
            parse_quote!(
                #[param(advanced)]
                struct S {
                    a: f64,
                }
            ),
            "goes on a field or a variant, not on the type",
        ),
        (
            parse_quote!(
                struct S<T> {
                    a: T,
                }
            ),
            "does not support generic types",
        ),
        (
            parse_quote!(
                struct S(f64);
            ),
            "needs a struct with named fields",
        ),
        (
            parse_quote!(
                enum E {}
            ),
            "at least one variant",
        ),
        (
            parse_quote!(
                enum E {
                    A(f64),
                }
            ),
            "not tuple variants",
        ),
        (
            parse_quote!(
                enum E {
                    A,
                    #[param(advanced)]
                    B,
                }
            ),
            "a variant takes only the `param` attributes `rename`, `label` and `good_for`",
        ),
        (
            parse_quote!(
                enum E {
                    A,
                    #[param(rename = "a")]
                    B,
                }
            ),
            "two variants have the wire name `a`",
        ),
        (
            parse_quote!(
                enum E {
                    A { kind: u32 },
                }
            ),
            "cannot be named `kind`",
        ),
        (
            parse_quote!(
                enum E {
                    A,
                    B { sigma: f64 },
                }
            ),
            "variant `B` has settings of its own, so it needs `#[param(good_for",
        ),
        (
            parse_quote!(
                enum E {
                    #[param(good_for = " ")]
                    A { sigma: f64 },
                }
            ),
            "`good_for` is empty",
        ),
        (
            parse_quote!(
                enum E {
                    #[param(good_for = "A", good_for = "B")]
                    A { sigma: f64 },
                }
            ),
            "`good_for` is given twice",
        ),
    ];
    let show_if_cases: Vec<(DeriveInput, &str)> = vec![
        (
            parse_quote!(
                struct S {
                    a: bool,
                    #[param(show_if = "a ==")]
                    b: f64,
                }
            ),
            "`show_if` takes \"field\" (a bool field) or \"field == value\"",
        ),
        (
            parse_quote!(
                struct S {
                    a: bool,
                    #[param(show_if = "== x")]
                    b: f64,
                }
            ),
            "`show_if` takes",
        ),
        (
            parse_quote!(
                struct S {
                    a: bool,
                    #[param(show_if = "a != x")]
                    b: f64,
                }
            ),
            "`show_if` takes",
        ),
        (
            parse_quote!(
                struct S {
                    a: bool,
                    #[param(show_if = "a == x == y")]
                    b: f64,
                }
            ),
            "`show_if` takes",
        ),
        (
            parse_quote!(
                struct S {
                    a: bool,
                    #[param(show_if = "a..b")]
                    b: f64,
                }
            ),
            "`show_if` takes",
        ),
        (
            parse_quote!(
                struct S {
                    a: bool,
                    #[param(show_if = "a b")]
                    b: f64,
                }
            ),
            "`show_if` takes",
        ),
        (
            parse_quote!(
                struct S {
                    a: bool,
                    #[param(show_if = "")]
                    b: f64,
                }
            ),
            "`show_if` takes",
        ),
        (
            parse_quote!(
                struct S {
                    a: bool,
                    #[param(show_if = a)]
                    b: f64,
                }
            ),
            "expected string literal",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(show_if = "c")]
                    b: f64,
                    #[param(skip)]
                    c: bool,
                }
            ),
            "`show_if` names `c`, which is not a field of this struct or variant",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(show_if = "b == x")]
                    b: f64,
                }
            ),
            "`show_if` names the field it is on",
        ),
        (
            parse_quote!(
                struct S {
                    a: bool,
                    #[param(show_if = "a", show_if = "a")]
                    b: f64,
                }
            ),
            "`show_if` is given twice",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(label = "")]
                    b: f64,
                }
            ),
            "`label` is empty",
        ),
        (
            parse_quote!(
                enum E {
                    #[param(label = "A", label = "B")]
                    A,
                }
            ),
            "`label` is given twice",
        ),
        (
            parse_quote!(
                struct S {
                    #[param(default = 3)]
                    b: u32,
                }
            ),
            "a struct's field takes its default from the struct's `Default`",
        ),
        (
            parse_quote!(
                enum E {
                    A {
                        #[param(default = 1, default = 2)]
                        b: u32,
                    },
                }
            ),
            "`default` is given twice",
        ),
    ];
    for (input, expected) in cases.into_iter().chain(show_if_cases) {
        let message = error_of(input);
        assert!(
            message.contains(expected),
            "expected an error containing {expected:?}, got {message:?}"
        );
    }
}

#[test]
fn a_label_is_the_wire_name_in_sentence_case() {
    assert_eq!(sentence_case("spot_window"), "Spot window");
    assert_eq!(sentence_case("lanczos3"), "Lanczos3");
    assert_eq!(sentence_case("max_zncc_bar"), "Max zncc bar");
    assert_eq!(sentence_case(""), "");
}

#[test]
fn snake_case_splits_words_and_acronyms() {
    assert_eq!(snake_case("GrownPlane"), "grown_plane");
    assert_eq!(snake_case("HTTPServer"), "http_server");
    assert_eq!(snake_case("Plane2D"), "plane2_d");
    assert_eq!(snake_case("A"), "a");
}

#[test]
fn a_range_limit_its_type_cannot_hold_is_a_const_assertion() {
    // The assertion fails when the crate compiles, so the test reads the
    // expansion for it; `specs/params.md` § "Attributes" shows the error.
    let input: DeriveInput = parse_quote! {
        struct S {
            #[param(range = 300..)]
            count: u8,
            #[param(range = 1e39..=2e39, allow_non_finite)]
            gain: Option<f32>,
        }
    };
    let expansion = expand(&input).unwrap().to_string();
    for expected in [
        "int_limit_fits :: < u8 > (300i128)",
        "the `range` limit 300 of field `count` is outside the values of its type `u8`",
        "float_limit_fits :: < Option < f32 > >",
        "the `range` limit 1e39 of field `gain` is outside the values of its type `Option<f32>`",
        "the `range` limit 2e39 of field `gain` is outside the values of its type `Option<f32>`",
    ] {
        assert!(
            expansion.contains(expected),
            "no {expected:?} in {expansion}"
        );
    }
}

fn values_error_of(input: DeriveInput) -> String {
    match expand_values(&input) {
        Ok(_) => panic!("expected a compile error"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_well_formed_values_struct_and_enum_expand() {
    let input: DeriveInput = parse_quote! {
        struct R {
            /// Doc.
            #[value(unit = "deg", quantity = "turn", label = "Turn", rename = "turn", advanced)]
            a: f64,
            #[value(with = crate::to_array)]
            b: Vector3<f64>,
            #[value(skip)]
            c: Vec<u8>,
        }
    };
    let expansion = expand_values(&input).unwrap().to_string();
    for expected in [
        "impl :: sfmtool_params :: ValueField for R",
        "impl :: sfmtool_params :: Values for R",
        "field_type_of_return :: < Vector3 < f64 > , _ > (crate :: to_array)",
    ] {
        assert!(
            expansion.contains(expected),
            "no {expected:?} in {expansion}"
        );
    }
    // A values type implements no `ParamField`: it is never read back.
    assert!(!expansion.contains("ParamField for R"));
    let input: DeriveInput = parse_quote! {
        enum E {
            Unit,
            Named { x: Option<f64> },
            Boxed(Box<Inner>),
        }
    };
    let expansion = expand_values(&input).unwrap().to_string();
    assert!(expansion.contains("newtype_fields :: < Box < Inner > >"));
}

#[test]
fn bad_values_attributes_are_compile_errors() {
    let cases: Vec<(DeriveInput, &str)> = vec![
        (
            parse_quote!(
                struct R {
                    #[value(range = 0.0..=1.0)]
                    a: f64,
                }
            ),
            "unknown `value` attribute; a value field takes",
        ),
        (
            parse_quote!(
                struct R {
                    #[value(default = 1.0)]
                    a: f64,
                }
            ),
            "unknown `value` attribute",
        ),
        (
            parse_quote!(
                struct R {
                    #[value(skip, unit = "px")]
                    a: f64,
                }
            ),
            "a `skip` field is not a value",
        ),
        (
            parse_quote!(
                struct R {
                    #[value(with = a, with = b)]
                    a: f64,
                }
            ),
            "`with` is given twice",
        ),
        (
            parse_quote!(
                #[value(rename = "r")]
                struct R {
                    a: f64,
                }
            ),
            "`#[value]` goes on a field or a variant, not on the type",
        ),
        (
            parse_quote!(
                enum E {
                    Pair(f64, f64),
                }
            ),
            "variants with one unnamed field",
        ),
        (
            parse_quote!(
                struct R<T> {
                    a: T,
                }
            ),
            "`Values` does not support generic types",
        ),
    ];
    for (input, expected) in cases {
        let message = values_error_of(input);
        assert!(
            message.contains(expected),
            "expected an error containing {expected:?}, got {message:?}"
        );
    }
    // `with` is a value field's attribute only.
    let message = error_of(parse_quote!(
        struct S {
            #[param(with = f)]
            a: f64,
        }
    ));
    assert!(message.contains("unknown `param` attribute"), "{message}");
}
