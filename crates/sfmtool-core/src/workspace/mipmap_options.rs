// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The `mipmap_options` object of a workspace's `.sfm-workspace.json`, which
//! sets the JPEG qualities of the workspace's mip level files and the gamma its
//! photographs' reduced levels are averaged through:
//! [`read_mipmap_options`] reads it, and [`mipmap_options_json`] writes it.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::camera::image::Gamma;
use crate::camera::mipmap::MipmapOptions;

use super::WORKSPACE_FILE_NAME;

/// Why a workspace file's `mipmap_options` could not be read. Each names the
/// file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkspaceConfigError {
    /// The file could not be read.
    Io { path: PathBuf, error: String },
    /// The file is not valid JSON, or its top level is not an object.
    Json { path: PathBuf, error: String },
    /// The file's `mipmap_options` object is invalid: `key` is the key at
    /// fault (`None` when the value of `mipmap_options` itself is not an
    /// object), and `problem` says what is wrong, quoting the value.
    MipmapOptions {
        path: PathBuf,
        key: Option<String>,
        problem: String,
    },
}

impl WorkspaceConfigError {
    /// What is wrong, without the path of the file, for a report that gives the
    /// path beside the reason. The error's own message names the file.
    pub fn reason(&self) -> String {
        match self {
            Self::Io { error, .. } | Self::Json { error, .. } => error.clone(),
            Self::MipmapOptions {
                key: Some(key),
                problem,
                ..
            } => format!("mipmap_options.{key} {problem}"),
            Self::MipmapOptions {
                key: None, problem, ..
            } => format!("mipmap_options {problem}"),
        }
    }
}

impl fmt::Display for WorkspaceConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::Io { path, .. } | Self::Json { path, .. } | Self::MipmapOptions { path, .. }) =
            self;
        write!(f, "{}: {}", path.display(), self.reason())
    }
}

impl std::error::Error for WorkspaceConfigError {}

/// The `mipmap_options` a new workspace records, and those of a workspace whose
/// file has no `mipmap_options`: every mip level file is encoded at quality 95
/// and levels are averaged through sRGB. The reasons are in
/// `specs/core/camera/mipmaps.md` § "The workspace setting".
pub const NEW_WORKSPACE_MIPMAP_OPTIONS: MipmapOptions = MipmapOptions {
    jpeg_quality: 95,
    full_resolution_jpeg_quality: 95,
    gamma: Gamma::SRGB,
};

/// `options` as the `mipmap_options` object of `.sfm-workspace.json` holds
/// them, which [`read_mipmap_options`] reads back to `options`.
///
/// ```
/// use sfmtool_core::workspace::{mipmap_options_json, NEW_WORKSPACE_MIPMAP_OPTIONS};
///
/// let object = mipmap_options_json(&NEW_WORKSPACE_MIPMAP_OPTIONS);
/// assert_eq!(
///     object,
///     serde_json::json!({
///         "jpeg_quality": 95, "full_resolution_jpeg_quality": 95, "gamma": "sRGB",
///     })
/// );
/// ```
pub fn mipmap_options_json(options: &MipmapOptions) -> serde_json::Value {
    serde_json::json!({
        "jpeg_quality": options.jpeg_quality,
        "full_resolution_jpeg_quality": options.full_resolution_jpeg_quality,
        "gamma": options.gamma,
    })
}

/// Why a `mipmap_options` object is invalid: the key at fault, `None` when
/// the object is not a JSON object, and what is wrong, quoting the value.
/// It shows as `mipmap_options.<key> <problem>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidMipmapOptions {
    pub key: Option<String>,
    pub problem: String,
}

impl fmt::Display for InvalidMipmapOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.key {
            Some(key) => write!(f, "mipmap_options.{key} {}", self.problem),
            None => write!(f, "mipmap_options {}", self.problem),
        }
    }
}

impl std::error::Error for InvalidMipmapOptions {}

/// The quality keys of `mipmap_options`, each with its smallest and largest
/// value.
const QUALITY_KEYS: [(&str, u64, u64); 2] = [
    ("jpeg_quality", 1, 100),
    ("full_resolution_jpeg_quality", 1, 100),
];

/// The key of the gamma, `"sRGB"` or a number, sRGB when it is absent.
const GAMMA_KEY: &str = "gamma";

/// The retired key that set the out-of-core threshold, which development
/// builds wrote; it is read with no effect, whatever its value, since the
/// threshold is [`OUT_OF_CORE_LONG_SIDE`](crate::camera::mipmap::OUT_OF_CORE_LONG_SIDE).
const RETIRED_KEY: &str = "out_of_core_long_side";

/// The `mipmap_options` of `<root>/.sfm-workspace.json`:
/// [`NEW_WORKSPACE_MIPMAP_OPTIONS`] when the file has no `mipmap_options`.
///
/// The object holds the two qualities of [`MipmapOptions`], each a JSON
/// integer from 1 to 100, and may hold `gamma`, the string `"sRGB"` or a
/// number from 1 to 3 ([`Gamma`]), which is sRGB when absent. It may also
/// hold the retired `out_of_core_long_side`, which is ignored whatever its
/// value. A missing quality, an unknown key, a quality that is not a JSON
/// integer (`95.0`, `"95"`, `true`) or is out of range, or any other `gamma`
/// is an error naming the file, the key and the value, as is a file that
/// cannot be read or parsed.
///
/// ```
/// use sfmtool_core::workspace::{read_mipmap_options, NEW_WORKSPACE_MIPMAP_OPTIONS};
///
/// let root = tempfile::tempdir().unwrap();
/// let file = root.path().join(".sfm-workspace.json");
/// std::fs::write(&file, r#"{"version": 2}"#).unwrap();
/// assert_eq!(read_mipmap_options(root.path()).unwrap(), NEW_WORKSPACE_MIPMAP_OPTIONS);
/// std::fs::write(
///     &file,
///     r#"{"version": 2, "mipmap_options": {"out_of_core_long_side": 4096,
///         "jpeg_quality": 80, "full_resolution_jpeg_quality": 98, "gamma": 2.2}}"#,
/// )
/// .unwrap();
/// let options = read_mipmap_options(root.path()).unwrap();
/// assert_eq!((options.jpeg_quality, options.full_resolution_jpeg_quality), (80, 98));
/// assert_eq!(options.gamma.as_power(), Some(2.2));
/// ```
pub fn read_mipmap_options(root: &Path) -> Result<MipmapOptions, WorkspaceConfigError> {
    let path = root.join(WORKSPACE_FILE_NAME);
    let text = std::fs::read_to_string(&path).map_err(|e| WorkspaceConfigError::Io {
        path: path.clone(),
        error: e.to_string(),
    })?;
    let json: serde_json::Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .map_err(|e| WorkspaceConfigError::Json {
            path: path.clone(),
            error: e.to_string(),
        })?;
    let Some(top) = json.as_object() else {
        return Err(WorkspaceConfigError::Json {
            path,
            error: "the top level is not a JSON object".to_string(),
        });
    };
    match top.get("mipmap_options") {
        None => Ok(NEW_WORKSPACE_MIPMAP_OPTIONS),
        Some(value) => {
            parse_mipmap_options(value).map_err(|e| WorkspaceConfigError::MipmapOptions {
                path,
                key: e.key,
                problem: e.problem,
            })
        }
    }
}

/// The options a `mipmap_options` object holds, checked as
/// [`read_mipmap_options`] checks the file's: the two qualities, each a JSON
/// integer from 1 to 100, `gamma`, which may be absent, and the retired
/// `out_of_core_long_side` ignored.
///
/// ```
/// use sfmtool_core::workspace::parse_mipmap_options;
///
/// let object = serde_json::json!({
///     "jpeg_quality": 90, "full_resolution_jpeg_quality": 101,
/// });
/// let e = parse_mipmap_options(&object).unwrap_err();
/// assert_eq!(
///     e.to_string(),
///     "mipmap_options.full_resolution_jpeg_quality is 101; it must be an integer from 1 to 100"
/// );
/// ```
pub fn parse_mipmap_options(
    value: &serde_json::Value,
) -> Result<MipmapOptions, InvalidMipmapOptions> {
    let invalid = |key: Option<String>, problem: String| InvalidMipmapOptions { key, problem };
    let Some(object) = value.as_object() else {
        return Err(invalid(None, format!("is {value}, not a JSON object")));
    };
    if let Some(unknown) = object.keys().find(|k| {
        ![RETIRED_KEY, GAMMA_KEY].contains(&k.as_str())
            && !QUALITY_KEYS.iter().any(|(name, _, _)| name == k)
    }) {
        return Err(invalid(
            Some(unknown.clone()),
            "is not a key of mipmap_options, whose keys are jpeg_quality, \
             full_resolution_jpeg_quality and gamma"
                .to_string(),
        ));
    }
    let mut values = [0u64; 2];
    for ((name, min, max), out) in QUALITY_KEYS.iter().zip(values.iter_mut()) {
        let Some(v) = object.get(*name) else {
            return Err(invalid(Some(name.to_string()), "is missing".to_string()));
        };
        // `as_u64` is `Some` only for a JSON integer written without a
        // fraction or exponent, so 95.0 is refused.
        match v.as_u64() {
            Some(n) if (*min..=*max).contains(&n) => *out = n,
            _ => {
                return Err(invalid(
                    Some(name.to_string()),
                    format!("is {v}; it must be an integer from {min} to {max}"),
                ))
            }
        }
    }
    let gamma = match object.get(GAMMA_KEY) {
        None => Gamma::SRGB,
        Some(v) => Gamma::try_from(v.clone())
            .map_err(|e| invalid(Some(GAMMA_KEY.to_string()), e.to_string()))?,
    };
    Ok(MipmapOptions {
        jpeg_quality: values[0] as u8,
        full_resolution_jpeg_quality: values[1] as u8,
        gamma,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(file: &str) -> Result<MipmapOptions, WorkspaceConfigError> {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(WORKSPACE_FILE_NAME), file).unwrap();
        read_mipmap_options(dir.path())
    }

    fn with_options(options: &str) -> Result<MipmapOptions, WorkspaceConfigError> {
        read(&format!(
            r#"{{"version": 2, "feature_tool": "sfmtool", "mipmap_options": {options}}}"#
        ))
    }

    #[test]
    fn a_file_without_the_object_has_the_new_workspace_s_options() {
        assert_eq!(
            read(r#"{"version": 2}"#).unwrap(),
            NEW_WORKSPACE_MIPMAP_OPTIONS
        );
        assert_eq!(
            NEW_WORKSPACE_MIPMAP_OPTIONS,
            MipmapOptions {
                jpeg_quality: 95,
                full_resolution_jpeg_quality: 95,
                gamma: Gamma::SRGB,
            }
        );
    }

    #[test]
    fn a_valid_object_is_read() {
        let options =
            with_options(r#"{"jpeg_quality": 90, "full_resolution_jpeg_quality": 98}"#).unwrap();
        assert_eq!(
            options,
            MipmapOptions {
                jpeg_quality: 90,
                full_resolution_jpeg_quality: 98,
                gamma: Gamma::SRGB,
            },
            "an object without `gamma` has sRGB"
        );
        assert_eq!(options.quality_for_level(0), 98);
        assert_eq!(options.quality_for_level(3), 90);
    }

    #[test]
    fn a_gamma_is_srgb_or_a_number_and_is_written_back() {
        for (written, gamma) in [
            ("\"sRGB\"", Gamma::SRGB),
            ("2.2", Gamma::power(2.2).unwrap()),
            ("2", Gamma::power(2.0).unwrap()),
            ("2.0", Gamma::power(2.0).unwrap()),
            ("1", Gamma::power(1.0).unwrap()),
            ("3.0", Gamma::power(3.0).unwrap()),
        ] {
            let options = with_options(&format!(
                r#"{{"jpeg_quality": 90, "full_resolution_jpeg_quality": 98,
                    "gamma": {written}}}"#
            ))
            .unwrap();
            assert_eq!(options.gamma, gamma, "{written}");
            assert_eq!(options.gamma_for_level(0), None);
            assert_eq!(options.gamma_for_level(1), Some(gamma));
            assert_eq!(
                parse_mipmap_options(&mipmap_options_json(&options)).unwrap(),
                options
            );
        }
    }

    #[test]
    fn the_retired_threshold_is_read_with_no_effect_whatever_its_value() {
        for threshold in ["64", "1536", "0", "-5", "\"big\"", "null"] {
            let options = with_options(&format!(
                r#"{{"out_of_core_long_side": {threshold}, "jpeg_quality": 90,
                    "full_resolution_jpeg_quality": 98}}"#
            ))
            .unwrap();
            assert_eq!(
                options,
                MipmapOptions {
                    jpeg_quality: 90,
                    full_resolution_jpeg_quality: 98,
                    gamma: Gamma::SRGB,
                },
                "{threshold}"
            );
        }
    }

    #[test]
    fn each_invalid_object_is_an_error_naming_the_file_the_key_and_the_value() {
        let good = [
            ("jpeg_quality", "95"),
            ("full_resolution_jpeg_quality", "95"),
            ("gamma", "2.2"),
        ];
        let object = |replace: &str, value: Option<&str>, extra: &str| {
            let members: Vec<String> = good
                .iter()
                .filter_map(|(k, v)| {
                    if *k == replace {
                        value.map(|value| format!("\"{k}\": {value}"))
                    } else {
                        Some(format!("\"{k}\": {v}"))
                    }
                })
                .chain((!extra.is_empty()).then(|| extra.to_string()))
                .collect();
            format!("{{{}}}", members.join(", "))
        };
        for (options, key, shown) in [
            (
                object("jpeg_quality", None, ""),
                "jpeg_quality",
                "is missing",
            ),
            (
                object("full_resolution_jpeg_quality", None, ""),
                "full_resolution_jpeg_quality",
                "is missing",
            ),
            (
                object("", None, r#""tile_size": 32"#),
                "tile_size",
                "is not a key",
            ),
            (
                object("jpeg_quality", Some("95.0"), ""),
                "jpeg_quality",
                "is 95.0",
            ),
            (
                object("full_resolution_jpeg_quality", Some("\"95\""), ""),
                "full_resolution_jpeg_quality",
                "is \"95\"",
            ),
            (
                object("jpeg_quality", Some("true"), ""),
                "jpeg_quality",
                "is true",
            ),
            (
                object("jpeg_quality", Some("0"), ""),
                "jpeg_quality",
                "is 0",
            ),
            (
                object("full_resolution_jpeg_quality", Some("101"), ""),
                "full_resolution_jpeg_quality",
                "is 101",
            ),
            (
                object("gamma", Some("\"srgb\""), ""),
                "gamma",
                "is \"srgb\"",
            ),
            (object("gamma", Some("\"2.2\""), ""), "gamma", "is \"2.2\""),
            (object("gamma", Some("0.45"), ""), "gamma", "is 0.45"),
            (object("gamma", Some("3.01"), ""), "gamma", "is 3.01"),
            (object("gamma", Some("-2"), ""), "gamma", "is -2"),
            (object("gamma", Some("null"), ""), "gamma", "is null"),
            (object("gamma", Some("true"), ""), "gamma", "is true"),
        ] {
            let e = with_options(&options).unwrap_err();
            let message = e.to_string();
            assert!(
                matches!(&e, WorkspaceConfigError::MipmapOptions { key: Some(k), .. } if k == key),
                "{options}: {message}"
            );
            assert!(message.contains(WORKSPACE_FILE_NAME), "{message}");
            assert!(
                message.contains(&format!("mipmap_options.{key} {shown}")),
                "{options}: {message}"
            );
        }
        let e = with_options("[95, 95]").unwrap_err();
        assert!(
            matches!(e, WorkspaceConfigError::MipmapOptions { key: None, .. }),
            "{e}"
        );
    }

    #[test]
    fn an_unreadable_or_unparsable_file_is_an_error_naming_it() {
        let e = read("{not json").unwrap_err();
        assert!(matches!(e, WorkspaceConfigError::Json { .. }), "{e}");
        assert!(e.to_string().contains(WORKSPACE_FILE_NAME), "{e}");
        let dir = tempfile::tempdir().unwrap();
        let e = read_mipmap_options(dir.path()).unwrap_err();
        assert!(matches!(e, WorkspaceConfigError::Io { .. }), "{e}");
    }
}
