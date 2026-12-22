// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The `ParamField` implementations of the Rust types this crate covers,
//! used directly, and the error messages.

use serde_json::{json, Value};

use crate::{
    Constraints, FieldType, Limit, ParamField, ParamPath, ParamsError, ParamsErrorKind, Range,
    ValueField,
};

fn root() -> ParamPath {
    ParamPath::root()
}

fn range(start: Option<Limit>, end: Option<Limit>, end_inclusive: bool) -> Range {
    Range {
        start,
        end,
        end_inclusive,
    }
}

#[test]
fn integers_take_whole_numbers_their_type_holds() {
    assert_eq!(u8::from_field_value(&json!(255), &root()), Ok(255));
    assert_eq!(i32::from_field_value(&json!(-7), &root()), Ok(-7));
    // A float with no fraction counts as JSON Schema's integer does.
    assert_eq!(u32::from_field_value(&json!(3.0), &root()), Ok(3));
    assert_eq!(
        u64::from_field_value(&json!(u64::MAX), &root()),
        Ok(u64::MAX)
    );

    let err = u8::from_field_value(&json!(256), &root()).unwrap_err();
    assert_eq!(
        *err.kind(),
        ParamsErrorKind::OutOfRange {
            value: "256".to_owned(),
            range: range(Some(Limit::Integer(0)), Some(Limit::Integer(255)), true),
        }
    );
    let err = usize::from_field_value(&json!(-1), &root()).unwrap_err();
    assert!(matches!(err.kind(), ParamsErrorKind::OutOfRange { .. }));
    // A whole float too large for any integer type is out of range too.
    let err = i64::from_field_value(&json!(1e40), &root()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "the settings value: 1e+40 is outside the range \
         -9223372036854775808..=9223372036854775807"
    );
    let err = i64::from_field_value(&json!(2.5), &root()).unwrap_err();
    assert_eq!(
        *err.kind(),
        ParamsErrorKind::WrongType {
            expected: "an integer".to_owned(),
            got: "the number 2.5".to_owned(),
        }
    );
    let err = u32::from_field_value(&json!("3"), &root()).unwrap_err();
    assert!(matches!(err.kind(), ParamsErrorKind::WrongType { .. }));
    assert_eq!(u8::field_type(), FieldType::Integer { min: 0, max: 255 });
}

#[test]
fn integer_ranges_are_checked() {
    let c = Constraints {
        range: Some(range(
            Some(Limit::Integer(1)),
            Some(Limit::Integer(10)),
            false,
        )),
        allow_non_finite: false,
    };
    assert!(1u32.check_field(&c, &root()).is_ok());
    assert!(9u32.check_field(&c, &root()).is_ok());
    let err = 10u32.check_field(&c, &root().key("n")).unwrap_err();
    assert_eq!(err.to_string(), "`n`: 10 is outside the range 1..10");
    assert!(0u32.check_field(&c, &root()).is_err());
}

#[test]
fn floats_write_non_finite_values_as_strings() {
    assert_eq!(f64::INFINITY.to_field_value(), json!("inf"));
    assert_eq!(f64::NEG_INFINITY.to_field_value(), json!("-inf"));
    assert_eq!(f64::NAN.to_field_value(), json!("nan"));
    assert_eq!(
        f64::from_field_value(&json!("-inf"), &root()),
        Ok(f64::NEG_INFINITY)
    );
    assert!(f64::from_field_value(&json!("nan"), &root())
        .unwrap()
        .is_nan());
    let err = f64::from_field_value(&json!("infinity"), &root()).unwrap_err();
    assert!(matches!(err.kind(), ParamsErrorKind::WrongType { .. }));
    // An f32 is written through its shortest decimal.
    assert_eq!(0.1f32.to_field_value(), json!(0.1));
    assert_eq!(f32::from_field_value(&json!(0.1), &root()), Ok(0.1f32));
    let err = f32::from_field_value(&json!(1e300), &root()).unwrap_err();
    assert!(matches!(err.kind(), ParamsErrorKind::OutOfRange { .. }));
}

#[test]
fn floats_are_finite_unless_allowed_and_in_range() {
    let refuse = Constraints::default();
    let err = f64::INFINITY
        .check_field(&refuse, &root().key("x"))
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "`x`: inf is not finite, and this field takes only finite numbers"
    );
    assert!(f32::NAN.check_field(&refuse, &root()).is_err());

    let r = range(Some(Limit::Float(-1.0)), Some(Limit::Float(1.0)), true);
    let allow = Constraints {
        range: Some(r),
        allow_non_finite: true,
    };
    // The range holds for finite values only.
    assert!(f64::NEG_INFINITY.check_field(&allow, &root()).is_ok());
    assert!(1.0f64.check_field(&allow, &root()).is_ok());
    let err = 1.5f64.check_field(&allow, &root()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "the settings value: 1.5 is outside the range -1.0..=1.0"
    );
}

#[test]
fn bools_and_strings_refuse_other_types() {
    assert_eq!(bool::from_field_value(&json!(true), &root()), Ok(true));
    assert_eq!(
        String::from_field_value(&json!("a"), &root()),
        Ok("a".to_owned())
    );
    let err = bool::from_field_value(&json!(1), &root()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "the settings value: expected a boolean, got the number 1"
    );
    let err = String::from_field_value(&json!(null), &root()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "the settings value: expected a string, got null"
    );
}

#[test]
fn lists_and_options_carry_paths_and_constraints_to_their_items() {
    let path = root().key("points");
    let v: Vec<u8> = Vec::from_field_value(&json!([1, 2, 3]), &path).unwrap();
    assert_eq!(v, vec![1, 2, 3]);
    assert_eq!(v.to_field_value(), json!([1, 2, 3]));

    let err = Vec::<u8>::from_field_value(&json!([1, 2, 300]), &path).unwrap_err();
    assert_eq!(err.path().to_string(), "points[2]");
    let err = Vec::<u8>::from_field_value(&json!({}), &path).unwrap_err();
    assert_eq!(err.to_string(), "`points`: expected a list, got an object");

    let c = Constraints {
        range: Some(range(None, Some(Limit::Float(1.0)), true)),
        allow_non_finite: false,
    };
    let err = vec![0.5f64, 2.0].check_field(&c, &path).unwrap_err();
    assert_eq!(
        err.to_string(),
        "`points[1]`: 2.0 is outside the range ..=1.0"
    );

    assert_eq!(
        Option::<f64>::from_field_value(&Value::Null, &root()),
        Ok(None)
    );
    assert_eq!(
        Option::<f64>::from_field_value(&json!(2), &root()),
        Ok(Some(2.0))
    );
    assert_eq!(None::<f64>.to_field_value(), Value::Null);
    assert!(Some(2.0f64).check_field(&c, &root()).is_err());
    assert!(None::<f64>.check_field(&c, &root()).is_ok());
    assert_eq!(
        Option::<Vec<bool>>::field_type(),
        FieldType::Optional(Box::new(FieldType::List(Box::new(FieldType::Bool))))
    );
}

#[test]
fn paths_display_keys_and_indexes() {
    let path = root()
        .key("fit")
        .key("localize")
        .key("points")
        .index(3)
        .key("radius");
    assert_eq!(path.to_string(), "fit.localize.points[3].radius");
    assert!(root().is_root());
    assert_eq!(root().index(0).to_string(), "[0]");
}

#[test]
fn every_error_says_what_was_wrong() {
    let at = |kind| ParamsError::new(root().key("a"), kind).to_string();
    assert_eq!(
        at(ParamsErrorKind::UnknownKey {
            known: vec!["x", "y"]
        }),
        "`a`: unknown key; the keys here are `x`, `y`"
    );
    assert_eq!(
        at(ParamsErrorKind::UnknownKey { known: vec![] }),
        "`a`: unknown key; this object takes no keys"
    );
    assert_eq!(
        at(ParamsErrorKind::UnknownVariant {
            got: "z".to_owned(),
            valid: vec!["x", "y", "w"]
        }),
        "`a`: unknown variant \"z\"; expected \"x\", \"y\" or \"w\""
    );
    assert_eq!(
        at(ParamsErrorKind::MissingKind { valid: vec!["x"] }),
        "`a`: missing \"kind\", which names the variant: \"x\""
    );
    assert_eq!(
        at(ParamsErrorKind::CannotEdit {
            reason: "the list has 2 elements".to_owned()
        }),
        "`a`: the list has 2 elements"
    );
}

#[test]
fn ranges_display_as_rust_writes_them() {
    let i = |v| Some(Limit::Integer(v));
    assert_eq!(range(i(1), i(2048), true).to_string(), "1..=2048");
    assert_eq!(range(i(0), None, false).to_string(), "0..");
    assert_eq!(range(None, i(5), false).to_string(), "..5");
    assert_eq!(
        range(Some(Limit::Float(0.0)), Some(Limit::Float(90.0)), true).to_string(),
        "0.0..=90.0"
    );
    // An integer limit against a float, and a float limit against an integer.
    assert!(range(i(0), i(1), true).contains_float(0.5));
    assert!(!range(Some(Limit::Float(0.5)), None, false).contains_integer(0));
    assert!(!range(i(0), None, false).contains_float(f64::NAN));
}
