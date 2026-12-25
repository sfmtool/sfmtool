// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The camera model registry: every model declared once, in the table of
//! [`sfmtool_archive_io::with_camera_models!`], and both conversions between the
//! wire type [`SfmrCamera`] and the computation type [`CameraModel`] generated
//! from it by `camera_models!` below. The table is in `sfmtool-archive-io`, below
//! the format crates, which check the cameras they read and write against it.
//!
//! For a fixed-arity model each serialized parameter name is the
//! `CameraModel` field's identifier, so the compiler checks the table against
//! the enum; the models in the `custom` block (`SFMTOOL_FISHEYE` and
//! `SFMTOOL_PINHOLE`) have hand-written conversions. Why the two types are
//! kept apart and what the compiler enforces are in
//! `specs/core/camera/camera-model-registry.md`; the models and their
//! parameter names are listed in `specs/formats/sfmr-file-format.md`
//! § "4. Cameras".

use std::borrow::Cow;
use std::collections::BTreeMap;

use sfmtool_archive_io::{
    check_camera_parameters, CameraParameterError, FIXED_ARITY_CAMERA_MODELS,
};
use sfmtool_sfmr_format::SfmrCamera;

use super::{CameraIntrinsics, CameraIntrinsicsError, CameraModel};

/// Derive the `SfmrCamera` boundary from the table of camera models that
/// `sfmtool_archive_io::with_camera_models!` hands it.
///
/// Two blocks:
///
/// - `fixed_arity` — models whose parameter list is a fixed set of `f64`
///   fields, or empty. `Variant => "MODEL_NAME" { field, … }`. Both serialization
///   directions are generated, with each key coming from `stringify!` on the
///   field identifier.
/// - `custom` — models whose parameter list is not a fixed set of `f64`
///   fields. `Variant => "MODEL_NAME" as CONST_NAME, "domain_end"`. Only the name is
///   registered; serialization is hand-written and intercepts the conversion
///   before the fixed-arity path is reached.
///
/// The invocation is compiler-checked against the enum: a field the variant
/// lacks, a field it has but the table omits, or a variant missing from the
/// table altogether are each a build failure — the last because
/// `model_name` and `fixed_arity_params` would become non-exhaustive matches.
macro_rules! camera_models {
    (
        fixed_arity {
            $( $fx_variant:ident => $fx_name:literal { $( $field:ident ),* $(,)? } ),+ $(,)?
        }
        custom {
            $( $cu_variant:ident => $cu_name:literal as $cu_const:ident, $cu_end:literal ),+ $(,)?
        }
    ) => {
        $(
            /// The `.sfmr` model-name string for the custom model of the same
            /// name, so the dispatch site need not respell it.
            pub(crate) const $cu_const: &str = $cu_name;
        )+

        /// Number of camera models the registry knows about, fixed-arity and
        /// custom together.
        ///
        /// Because the generated matches are exhaustive, this is also the
        /// number of [`CameraModel`] variants. Its whole job is to let the
        /// test corpus assert its own completeness — a variant cannot be
        /// registered (which the compiler forces) and then silently left
        /// untested — so it is test-only rather than dead weight in a release
        /// build.
        #[cfg(test)]
        pub(crate) const MODEL_COUNT: usize =
            [$( $fx_name ),+].len() + [$( $cu_name ),+].len();

        impl CameraModel {
            /// Return the `.sfmr` model-name string for this camera model, the
            /// `model` that `cameras/metadata.json.zst` stores (`SFMTOOL_PINHOLE`,
            /// `OPENCV`, …). It is a COLMAP model name only for the COLMAP models.
            pub fn model_name(&self) -> &'static str {
                match self {
                    $( CameraModel::$fx_variant { .. } => $fx_name, )+
                    $( CameraModel::$cu_variant { .. } => $cu_name, )+
                }
            }
        }

        /// Serialize a fixed-arity model's parameters, keyed by field name.
        ///
        /// Custom models are intercepted by the caller and reaching this with
        /// one is a bug, not bad input.
        fn fixed_arity_params(model: &CameraModel) -> BTreeMap<String, f64> {
            let mut parameters = BTreeMap::new();
            match model {
                $(
                    CameraModel::$fx_variant { $( $field ),* } => {
                        $( parameters.insert(stringify!($field).to_string(), *$field); )*
                    }
                )+
                $(
                    CameraModel::$cu_variant { .. } => unreachable!(
                        "`{}` has a variable-length parameter list and is serialized by \
                         its own arm in `From<&CameraIntrinsics> for SfmrCamera`",
                        $cu_name
                    ),
                )+
            }
            parameters
        }

        /// A fixed-arity model's parameter names in declaration order — the
        /// same field identifiers `fixed_arity_params` keys its map with, in
        /// the order the registry lists them rather than the order a
        /// `BTreeMap` hands them back.
        ///
        /// Custom models are intercepted by [`CameraModel::parameter_names`]
        /// and reaching this with one is a bug, not bad input.
        fn fixed_arity_param_names(model: &CameraModel) -> &'static [&'static str] {
            match model {
                $(
                    CameraModel::$fx_variant { .. } => &[$( stringify!($field) ),*],
                )+
                $(
                    CameraModel::$cu_variant { .. } => unreachable!(
                        "`{}` has a variable-length parameter list and names its \
                         parameters in its own arm of `CameraModel::parameter_names`",
                        $cu_name
                    ),
                )+
            }
        }

        /// Deserialize a fixed-arity model, reading each field by its own name.
        ///
        /// A name that is not registered is [`CameraParameterError::UnknownModel`];
        /// custom model names reach here only if the caller failed to
        /// intercept them, and are reported the same way.
        fn fixed_arity_from_sfmr(
            model: &str,
            params: &BTreeMap<String, f64>,
        ) -> Result<CameraModel, CameraIntrinsicsError> {
            match model {
                $(
                    $fx_name => Ok(CameraModel::$fx_variant {
                        $( $field: get_param(params, model, stringify!($field))?, )*
                    }),
                )+
                other => Err(CameraParameterError::UnknownModel(other.to_string()).into()),
            }
        }
    };
}

sfmtool_archive_io::with_camera_models!(camera_models);

/// A fixed-arity model looked up by its model-name string: the name as the
/// table holds it and its parameter names in declaration order, or `None` for a
/// name that is not a fixed-arity model (a custom model included).
///
/// The one way to ask what a model would carry before there is a camera of it,
/// which a caller building a camera of a named model from another camera's
/// parameters needs.
pub(crate) fn fixed_arity_model_by_name(
    model: &str,
) -> Option<(&'static str, &'static [&'static str])> {
    FIXED_ARITY_CAMERA_MODELS
        .iter()
        .find(|(name, _)| *name == model)
        .copied()
}

impl CameraModel {
    /// This model's parameter names in **declaration order** — the order the
    /// registry declares them in, which is the order a parameter table should
    /// print them in.
    ///
    /// [`SfmrCamera`]'s `parameters` is a `BTreeMap`, so reading the names off
    /// a serialized camera gives lexicographic order instead. That is wrong
    /// twice over: it separates related terms (a principal point lands between
    /// two focal lengths), and it orders the spline models' `bspline_c10`
    /// before `bspline_c2`.
    ///
    /// The result is always a permutation of the keys
    /// `SfmrCamera::from(&CameraIntrinsics)` writes for the same camera, which
    /// is what keeps a table built from it from silently dropping a parameter
    /// when a model gains one.
    ///
    /// Owned `Cow`s rather than a `&'static [&'static str]` because the two
    /// spline models' trailing `bspline_c{i}` names depend on the coefficient
    /// count and so cannot be static. Every fixed-arity model borrows
    /// throughout and allocates only the `Vec`.
    pub fn parameter_names(&self) -> Vec<Cow<'static, str>> {
        // Custom models first, exactly as `From<&CameraIntrinsics>` does: a
        // variable-length parameter list is not recoverable from field
        // identifiers, so it never reaches the generated table.
        match self {
            CameraModel::SfmtoolFisheye { bspline, .. } => {
                spline_parameter_names("bspline_theta_max", bspline.len())
            }
            CameraModel::SfmtoolPinhole { bspline, .. } => {
                spline_parameter_names("bspline_rho_max", bspline.len())
            }
            fixed => fixed_arity_param_names(fixed)
                .iter()
                .copied()
                .map(Cow::Borrowed)
                .collect(),
        }
    }

    /// The note a beta model carries, or `None` for a settled one.
    ///
    /// "Beta" here means the *parameterization* is not frozen — the basis, the
    /// knot layout, the parameter names. A change to it changes the meaning of
    /// a stored camera, so it comes with a new `.sfmr` version whose reader
    /// converts an older file and which `sfm ws upgrade` brings files to, as
    /// `specs/formats/format-versions.md` says for any changed meaning. It
    /// says nothing about the quality of the projection.
    ///
    /// One string for both of them rather than one apiece: the note is a
    /// statement about the spline parameterization the two share, and two
    /// copies of it would be two things to keep in step. Any model not named
    /// here is settled, which is the right default for a model that is added
    /// and forgotten about.
    ///
    /// See `specs/formats/sfmtool-camera-models.md`.
    pub fn beta_note(&self) -> Option<&'static str> {
        match self {
            CameraModel::SfmtoolFisheye { .. } | CameraModel::SfmtoolPinhole { .. } => {
                Some(BETA_NOTE)
            }
            _ => None,
        }
    }
}

/// What [`CameraModel::beta_note`] returns for the two spline models.
const BETA_NOTE: &str = "Beta: the parameterization — the basis, the knot layout, the parameter \
                         names — may still change. A change comes with a new .sfmr version, \
                         which sfm ws upgrade converts a file to.";

impl CameraIntrinsics {
    /// This camera's parameters as `(name, value)` pairs in **declaration
    /// order** — what a parameter table prints, top to bottom.
    ///
    /// [`CameraModel::parameter_names`] supplies the order and
    /// `SfmrCamera::from` the values, so the two cannot disagree about which
    /// parameters a model has: the names are a permutation of the keys that
    /// conversion writes (asserted over the registry corpus), which is what
    /// keeps a table built from this from silently dropping a parameter when a
    /// model gains one.
    pub fn parameters(&self) -> Vec<(Cow<'static, str>, f64)> {
        let wire = SfmrCamera::from(self);
        self.model
            .parameter_names()
            .into_iter()
            .filter_map(|name| {
                let value = *wire.parameters.get(name.as_ref())?;
                Some((name, value))
            })
            .collect()
    }
}

/// The parameter names of a spline model in declaration order: the three named
/// parameters both carry, the domain end under `domain_end_key`, then the
/// declared coefficient count and `bspline_c0..bspline_c{n−1}` in **index**
/// order.
///
/// The mirror of what the two spline arms of `From<&CameraIntrinsics> for
/// SfmrCamera` and [`insert_bspline`] write, in the order a `BTreeMap` cannot
/// keep. The permutation test over the registry corpus is what holds the two
/// lists together, since these names are string literals on both sides.
fn spline_parameter_names(domain_end_key: &'static str, n: usize) -> Vec<Cow<'static, str>> {
    let mut names: Vec<Cow<'static, str>> = vec![
        Cow::Borrowed("focal_length"),
        Cow::Borrowed("principal_point_x"),
        Cow::Borrowed("principal_point_y"),
        Cow::Borrowed(domain_end_key),
        Cow::Borrowed("bspline_coeff_count"),
    ];
    names.extend((0..n).map(|i| Cow::Owned(format!("bspline_c{i}"))));
    names
}

/// Read one parameter out of an [`SfmrCamera`] parameter map.
fn get_param(
    params: &BTreeMap<String, f64>,
    model: &str,
    name: &str,
) -> Result<f64, CameraIntrinsicsError> {
    params.get(name).copied().ok_or_else(|| {
        CameraParameterError::MissingParameter {
            model: model.to_string(),
            parameter: name.to_string(),
        }
        .into()
    })
}

/// Read the radial spline of a spline model's parameters: the domain end under
/// `domain_end_key` (`bspline_theta_max` for the fisheye, `bspline_rho_max` for
/// the pinhole) and the coefficients `bspline_c0..bspline_c{N−1}`, where
/// `bspline_coeff_count` is `N`. Returns `(domain_end, coefficients)`.
///
/// `check_camera_parameters` has already found the count, the coefficients and
/// the domain end to be ones the models can use.
fn get_bspline(
    params: &BTreeMap<String, f64>,
    model: &str,
    domain_end_key: &str,
) -> Result<(f64, Vec<f64>), CameraIntrinsicsError> {
    let n = get_param(params, model, "bspline_coeff_count")? as usize;
    let bspline = (0..n)
        .map(|i| get_param(params, model, &format!("bspline_c{i}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((get_param(params, model, domain_end_key)?, bspline))
}

/// Write the declared coefficient count and one key per coefficient — the
/// half of the spline head that is identical across both spline models (the
/// domain end, whose key name differs, is written by the caller). Read back by
/// [`get_bspline`].
fn insert_bspline(parameters: &mut BTreeMap<String, f64>, bspline: &[f64]) {
    parameters.insert("bspline_coeff_count".to_string(), bspline.len() as f64);
    for (i, c) in bspline.iter().enumerate() {
        parameters.insert(format!("bspline_c{i}"), *c);
    }
}

impl TryFrom<&SfmrCamera> for CameraIntrinsics {
    type Error = CameraIntrinsicsError;

    fn try_from(cam: &SfmrCamera) -> Result<Self, Self::Error> {
        let p = &cam.parameters;
        let m = cam.model.as_str();
        check_camera_parameters(m, cam.width, cam.height, p)?;

        // Custom models first: their parameter lists are not derivable from
        // field identifiers, so they never reach the fixed-arity table.
        let model = match m {
            SFMTOOL_FISHEYE => {
                let (bspline_theta_max, bspline) = get_bspline(p, m, "bspline_theta_max")?;
                CameraModel::SfmtoolFisheye {
                    focal_length: get_param(p, m, "focal_length")?,
                    principal_point_x: get_param(p, m, "principal_point_x")?,
                    principal_point_y: get_param(p, m, "principal_point_y")?,
                    bspline_theta_max,
                    bspline,
                }
            }
            SFMTOOL_PINHOLE => {
                let (bspline_rho_max, bspline) = get_bspline(p, m, "bspline_rho_max")?;
                CameraModel::SfmtoolPinhole {
                    focal_length: get_param(p, m, "focal_length")?,
                    principal_point_x: get_param(p, m, "principal_point_x")?,
                    principal_point_y: get_param(p, m, "principal_point_y")?,
                    bspline_rho_max,
                    bspline,
                }
            }
            other => fixed_arity_from_sfmr(other, p)?,
        };

        Ok(CameraIntrinsics {
            model,
            width: cam.width,
            height: cam.height,
            rolling_shutter: None,
        })
    }
}

impl From<&CameraIntrinsics> for SfmrCamera {
    fn from(cam: &CameraIntrinsics) -> Self {
        // Matching the custom models here — rather than inside
        // `fixed_arity_params` — is what keeps this exhaustive over the enum:
        // a new variant that the registry does not cover fails to compile in
        // the generated match, and one it does cover lands in `fixed`.
        let parameters = match &cam.model {
            CameraModel::SfmtoolFisheye {
                focal_length,
                principal_point_x,
                principal_point_y,
                bspline_theta_max,
                bspline,
            } => {
                let mut parameters = BTreeMap::new();
                parameters.insert("focal_length".to_string(), *focal_length);
                parameters.insert("principal_point_x".to_string(), *principal_point_x);
                parameters.insert("principal_point_y".to_string(), *principal_point_y);
                parameters.insert("bspline_theta_max".to_string(), *bspline_theta_max);
                insert_bspline(&mut parameters, bspline);
                parameters
            }
            CameraModel::SfmtoolPinhole {
                focal_length,
                principal_point_x,
                principal_point_y,
                bspline_rho_max,
                bspline,
            } => {
                let mut parameters = BTreeMap::new();
                parameters.insert("focal_length".to_string(), *focal_length);
                parameters.insert("principal_point_x".to_string(), *principal_point_x);
                parameters.insert("principal_point_y".to_string(), *principal_point_y);
                parameters.insert("bspline_rho_max".to_string(), *bspline_rho_max);
                insert_bspline(&mut parameters, bspline);
                parameters
            }
            fixed => fixed_arity_params(fixed),
        };

        SfmrCamera {
            model: cam.model_name().to_string(),
            width: cam.width,
            height: cam.height,
            parameters,
            per_image_adjustments: Vec::new(),
            rolling_shutter_scanlines: None,
        }
    }
}
