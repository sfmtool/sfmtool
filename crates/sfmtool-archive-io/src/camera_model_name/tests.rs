// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn only_the_former_name_is_converted() {
    let converted = |name: &str| {
        let mut name = name.to_string();
        convert_former_camera_model_name(&mut name);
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

#[test]
fn the_former_name_is_refused_naming_its_camera() {
    assert_eq!(
        validate_camera_model_names(["PINHOLE", "SIMPLE_FISHEYE"]),
        Ok(())
    );
    assert_eq!(
        validate_camera_model_names(["PINHOLE", "EQUIDISTANT_FISHEYE"]),
        Err(
            "camera 1 has the model EQUIDISTANT_FISHEYE, a name only older format versions use; \
             this version names the same model SIMPLE_FISHEYE"
                .to_string()
        )
    );
}
