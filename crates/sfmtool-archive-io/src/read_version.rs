// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rule by which a reader accepts or refuses a file's format version, which
//! every format shares, and the text of the refusals that the `.sfmr`,
//! `.matches`, `.sift` and `.camrig` formats word alike.

use std::path::Path;

/// Why [`check_read_version`] refuses a version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionRefusal {
    /// The version is from 1 to the one below the oldest version read.
    NoLongerRead {
        /// The file's version.
        version: u32,
    },
    /// The version is 0, which no format has used, or newer than the current
    /// one, whose layout this build does not know.
    Unsupported,
}

/// Check that a reader whose oldest version read is `OLDEST` and whose current
/// version is `CURRENT` reads a file of `version`.
///
/// The two are const parameters so that a crate whose constants are not
/// `1 <= OLDEST <= CURRENT` does not compile:
///
/// ```compile_fail
/// let _ = sfmtool_archive_io::check_read_version::<3, 2>(2);
/// ```
///
/// ```compile_fail
/// let _ = sfmtool_archive_io::check_read_version::<0, 2>(2);
/// ```
///
/// `version` is a `u64`, the widest unsigned integer a JSON number is read as,
/// so that a refusal can name a version too large for the `u32` a format holds.
///
/// ```
/// use sfmtool_archive_io::{check_read_version, VersionRefusal};
///
/// assert_eq!(check_read_version::<2, 3>(2), Ok(()));
/// assert_eq!(
///     check_read_version::<2, 3>(1),
///     Err(VersionRefusal::NoLongerRead { version: 1 })
/// );
/// assert_eq!(check_read_version::<2, 3>(4), Err(VersionRefusal::Unsupported));
/// ```
///
/// # Errors
///
/// The [`VersionRefusal`], which each format crate turns into its own error.
pub fn check_read_version<const OLDEST: u32, const CURRENT: u32>(
    version: u64,
) -> Result<(), VersionRefusal> {
    const {
        assert!(
            1 <= OLDEST && OLDEST <= CURRENT,
            "the oldest version read must be from 1 to the current version"
        );
    }
    match u32::try_from(version) {
        Ok(version) if (OLDEST..=CURRENT).contains(&version) => Ok(()),
        Ok(version) if (1..OLDEST).contains(&version) => {
            Err(VersionRefusal::NoLongerRead { version })
        }
        _ => Err(VersionRefusal::Unsupported),
    }
}

/// The message that refuses a file of `version` as an unsupported version of
/// `format`, a file extension such as `".sfmr"`, naming the versions this build
/// reads, `oldest` to `current`.
pub fn unsupported_version_message(
    format: &str,
    version: u64,
    oldest: u32,
    current: u32,
) -> String {
    format!(
        "unsupported {format} format version {version} (this build reads versions {oldest} to \
         {current})"
    )
}

/// The message that refuses the file at `path`, of a `version` of `format` (a
/// file extension such as `".sfmr"`) below `oldest`, the oldest version read.
///
/// It names `last_release`, the last sfmtool release that reads the version, so
/// that the user can upgrade the workspace with that release.
pub fn version_no_longer_read_message(
    path: &Path,
    format: &str,
    version: u32,
    oldest: u32,
    last_release: &str,
) -> String {
    let refusal = version_no_longer_read(format, version, oldest, last_release);
    format!("{} {refusal}", path.display())
}

/// [`version_no_longer_read_message`] without the path, for a report that gives
/// the path beside the reason. It begins "it is a version".
pub fn version_no_longer_read_reason(
    format: &str,
    version: u32,
    oldest: u32,
    last_release: &str,
) -> String {
    let refusal = version_no_longer_read(format, version, oldest, last_release);
    format!("it {refusal}")
}

/// What the two functions above say after the file.
fn version_no_longer_read(format: &str, version: u32, oldest: u32, last_release: &str) -> String {
    format!(
        "is a version {version} {format} file, and this sfmtool reads {format} files of \
         version {oldest} or later. sfmtool {last_release} is the last release that reads \
         version {version}: install it, run `sfm ws upgrade` on the workspace, then use the \
         file with this release."
    )
}

#[cfg(test)]
mod tests;
