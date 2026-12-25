// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// The parameters a panorama had in an older version, from its four values.
fn former_parameters(values: [f64; 4]) -> BTreeMap<String, f64> {
    EQUIRECTANGULAR_FORMER_PARAMETERS
        .iter()
        .map(|name| name.to_string())
        .zip(values)
        .collect()
}

/// The four values of the full panorama of a `w × h` image.
fn full(w: u32, h: u32) -> [f64; 4] {
    let (w, h) = (f64::from(w), f64::from(h));
    [w / TAU, h / PI, w / 2.0, h / 2.0]
}

/// What `values` on a `w × h` image converts to, as camera 3 of a file.
fn converted(values: [f64; 4], w: u32, h: u32) -> Result<BTreeMap<String, f64>, String> {
    let mut parameters = former_parameters(values);
    let mut model = "EQUIRECTANGULAR".to_string();
    convert_former_camera(3, &mut model, w, h, &mut parameters)?;
    assert_eq!(model, "EQUIRECTANGULAR");
    Ok(parameters)
}

#[test]
fn only_the_former_name_is_converted_and_keeps_its_parameters() {
    let parameters = BTreeMap::from([("focal_length".to_string(), 130.0)]);
    let converted = |name: &str| {
        let (mut name, mut kept) = (name.to_string(), parameters.clone());
        convert_former_camera(0, &mut name, 640, 480, &mut kept).unwrap();
        assert_eq!(kept, parameters);
        name
    };
    assert_eq!(converted("EQUIDISTANT_FISHEYE"), "SIMPLE_FISHEYE");
    for name in [
        "SIMPLE_FISHEYE",
        "SIMPLE_RADIAL_FISHEYE",
        "equidistant_fisheye",
        "",
    ] {
        assert_eq!(converted(name), name);
    }
}

/// The four values of a full panorama are dropped, however they were rounded:
/// exact, from another order of the same arithmetic, scaled from another size,
/// or printed to four decimals.
#[test]
fn a_full_panorama_loses_its_four_values() {
    for (w, h) in [(2000, 1000), (1001, 500), (3841, 1921), (65535, 32767)] {
        let exact = full(w, h);
        let scaled = full(977, 489);
        let (sx, sy) = (f64::from(w) / 977.0, f64::from(h) / 489.0);
        for values in [
            exact,
            [
                f64::from(w) / 2.0 / PI,
                1.0 / (PI / f64::from(h)),
                exact[2],
                exact[3],
            ],
            [
                scaled[0] * sx,
                scaled[1] * sy,
                scaled[2] * sx,
                scaled[3] * sy,
            ],
            exact.map(|v| (v * 1e4).round() / 1e4),
        ] {
            assert_eq!(converted(values, w, h), Ok(BTreeMap::new()), "{w}x{h}");
        }
    }
}

/// Each value alone may move the image's edge by a hundredth of a pixel and no
/// further; a value that is not a number describes no panorama.
#[test]
fn a_partial_panorama_is_refused_naming_its_camera() {
    let exact = full(2000, 1000);
    // How far one unit of each value moves the edge of the image.
    for (k, per_unit) in [PI, PI / 2.0, 1.0, 1.0].into_iter().enumerate() {
        for (off_px, reads) in [(0.009, true), (0.011, false)] {
            for sign in [-1.0, 1.0] {
                let mut values = exact;
                values[k] += sign * off_px / per_unit;
                assert_eq!(converted(values, 2000, 1000).is_ok(), reads, "{k} {off_px}");
            }
        }
        let mut values = exact;
        values[k] = f64::NAN;
        assert!(converted(values, 2000, 1000).is_err());
    }
    assert_eq!(
        converted([500.0, 400.0, 1000.0, 500.0], 2000, 1000),
        Err(
            "camera 3 is a partial EQUIRECTANGULAR panorama (focal lengths 500, 400 and \
             principal point 1000, 500 on a 2000x1000 image), and partial panoramas are no \
             longer supported: an EQUIRECTANGULAR camera is always the full 360° × 180° \
             panorama of its image, which for this size has focal lengths 318.3098861837907, \
             318.3098861837907 and principal point 1000, 500"
                .to_string()
        )
    );
}

#[test]
fn a_former_panorama_without_one_of_its_values_is_refused() {
    for name in EQUIRECTANGULAR_FORMER_PARAMETERS {
        let mut parameters = former_parameters(full(2000, 1000));
        parameters.remove(name);
        let mut model = "EQUIRECTANGULAR".to_string();
        assert_eq!(
            convert_former_camera(1, &mut model, 2000, 1000, &mut parameters),
            Err(format!("camera 1 is EQUIRECTANGULAR and has no {name}"))
        );
    }
}

#[test]
fn the_former_forms_are_refused_naming_their_camera() {
    let none = BTreeMap::new();
    let four = former_parameters(full(2000, 1000));
    let mut one = four.clone();
    one.remove("focal_length_y");
    let focal = one.remove("focal_length_x").unwrap();
    one.insert("focal_length".to_string(), focal);
    assert_eq!(
        validate_stored_cameras([
            ("PINHOLE", 2000, 1000, &four),
            ("SIMPLE_FISHEYE", 2000, 1000, &one),
            ("EQUIRECTANGULAR", 2000, 1000, &none)
        ]),
        Ok(())
    );
    assert_eq!(
        validate_stored_cameras([
            ("PINHOLE", 2000, 1000, &four),
            ("EQUIDISTANT_FISHEYE", 2000, 1000, &none)
        ]),
        Err(
            "camera 1 has the model EQUIDISTANT_FISHEYE, a name only older format versions use; \
             this version names the same model SIMPLE_FISHEYE"
                .to_string()
        )
    );
    assert_eq!(
        validate_stored_cameras([
            ("EQUIRECTANGULAR", 2000, 1000, &none),
            ("EQUIRECTANGULAR", 2000, 1000, &four)
        ]),
        Err(
            "camera 1 is EQUIRECTANGULAR and has the parameter focal_length_x; the model has no \
             parameters in this format version, since it is always the full 360° × 180° panorama \
             of its image size"
                .to_string()
        )
    );
}

/// Any other fault of a camera's parameters is refused by the rule the camera
/// type of `sfmtool-core` is built by, with the camera's index before it.
#[test]
fn a_camera_with_a_bad_parameter_is_refused_naming_it() {
    let good = former_parameters(full(2000, 1000));
    let mut mirrored = good.clone();
    mirrored.insert("focal_length_y".to_string(), -97.0);
    assert_eq!(
        validate_stored_cameras([
            ("PINHOLE", 2000, 1000, &good),
            ("PINHOLE", 2000, 1000, &mirrored)
        ]),
        Err(
            "camera 1: invalid parameter 'focal_length_y' for camera model 'PINHOLE': -97 is not \
             positive and finite"
                .to_string()
        )
    );
}
