// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The camera model whose stored name changed, which the `.sfmr` and `.camrig`
//! formats share: `SIMPLE_FISHEYE`, named `EQUIDISTANT_FISHEYE` in the versions
//! of both formats that sfmtool 0.4.1 and older releases wrote. The formats
//! differ only in the version at which the name changed, which each holds.

/// The stored name of the distortion-free equidistant fisheye camera model,
/// `θ = r / f`.
const SIMPLE_FISHEYE: &str = "SIMPLE_FISHEYE";

/// The name [`SIMPLE_FISHEYE`] has in a file of an older format version.
const SIMPLE_FISHEYE_FORMER_NAME: &str = "EQUIDISTANT_FISHEYE";

/// Replace a camera model name read from a file of an older format version by
/// the current one: `EQUIDISTANT_FISHEYE` becomes `SIMPLE_FISHEYE`, and every
/// other name stays as it is.
pub fn convert_former_camera_model_name(model: &mut String) {
    if model == SIMPLE_FISHEYE_FORMER_NAME {
        *model = SIMPLE_FISHEYE.to_string();
    }
}

/// Check that none of `models`, the model names of a file's cameras in order,
/// is one that only an older format version uses
/// (`EQUIDISTANT_FISHEYE`). The error names the camera and the current
/// name.
pub fn validate_camera_model_names<'a>(
    models: impl IntoIterator<Item = &'a str>,
) -> Result<(), String> {
    match models
        .into_iter()
        .position(|model| model == SIMPLE_FISHEYE_FORMER_NAME)
    {
        Some(camera) => Err(format!(
            "camera {camera} has the model {SIMPLE_FISHEYE_FORMER_NAME}, a name only older \
             format versions use; this version names the same model {SIMPLE_FISHEYE}"
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests;
