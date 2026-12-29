// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Reading a file from a path so that every error names the file:
//! [`with_archive`], [`with_file`] and the [`ArchiveFileError`] they raise.
//! [`with_file`] serves a format that is not an archive too.

use std::fs::File;
use std::path::Path;

use zip::ZipArchive;

use crate::ArchiveIoError;

/// A format crate's error type, able to name the file an error is about.
///
/// Implement it with [`impl_archive_file_error!`](crate::impl_archive_file_error).
pub trait ArchiveFileError: Sized {
    /// The error for a failure of the filesystem call `operation`, a phrase
    /// such as `"Failed to open file"`, on `path`.
    fn from_file_io(operation: &'static str, path: &Path, source: std::io::Error) -> Self;

    /// This error of reading the file at `path`, naming the file; as it is
    /// when it names its file already or is not about the file.
    fn in_file(self, path: &Path) -> Self;
}

/// Open the file at `path` and run `read` on it. An error of either names the
/// file ([`ArchiveFileError::in_file`]).
pub fn with_file<T, E: ArchiveFileError>(
    path: &Path,
    read: impl FnOnce(File) -> Result<T, E>,
) -> Result<T, E> {
    let file = File::open(path).map_err(|e| E::from_file_io("Failed to open file", path, e))?;
    read(file).map_err(|e| e.in_file(path))
}

/// Open the ZIP archive at `path` and run `read` on it. An error of either
/// names the file ([`ArchiveFileError::in_file`]).
///
/// # Example
///
/// ```no_run
/// # use std::path::Path;
/// # use sfmtool_archive_io::{ArchiveFileError, ArchiveIoError};
/// # fn read<E: ArchiveFileError + From<ArchiveIoError>>(path: &Path) -> Result<(), E> {
/// let metadata: serde_json::Value = sfmtool_archive_io::with_archive(path, |archive| {
///     Ok::<_, E>(sfmtool_archive_io::read_json_entry(archive, "metadata.json.zst")?)
/// })?;
/// # Ok(())
/// # }
/// ```
pub fn with_archive<T, E: ArchiveFileError + From<ArchiveIoError>>(
    path: &Path,
    read: impl FnOnce(&mut ZipArchive<File>) -> Result<T, E>,
) -> Result<T, E> {
    with_file(path, |file| {
        read(&mut ZipArchive::new(file).map_err(ArchiveIoError::Zip)?)
    })
}

/// Implement [`ArchiveFileError`] for a format crate's error enum, and give the
/// enum the trait's `in_file` as a method of its own.
///
/// The enum needs the variants `Io(std::io::Error)`, `IoPath { operation, path,
/// source }` and `InFile { path, source: Box<Self> }`. An `Io` becomes an
/// `IoPath` and every other variant goes inside an `InFile`, except `IoPath`,
/// `InFile` and each variant given as `kept:`, which are returned as they are:
/// one whose message names its file already, or one that is not about the file,
/// such as a cancel.
///
/// ```
/// #[derive(Debug)]
/// pub enum MyFormatError {
///     Io(std::io::Error),
///     IoPath {
///         operation: &'static str,
///         path: std::path::PathBuf,
///         source: std::io::Error,
///     },
///     InFile {
///         path: std::path::PathBuf,
///         source: Box<MyFormatError>,
///     },
///     Zip(zip::result::ZipError),
///     Json(serde_json::Error),
///     InvalidFormat(String),
///     ShapeMismatch(String),
///     Cancelled,
/// }
/// sfmtool_archive_io::impl_from_archive_io_error!(MyFormatError);
/// sfmtool_archive_io::impl_archive_file_error!(MyFormatError, kept: Cancelled);
///
/// let e = MyFormatError::InvalidFormat("x".into()).in_file("a.my".as_ref());
/// assert!(matches!(e, MyFormatError::InFile { path, .. } if path.ends_with("a.my")));
/// ```
#[macro_export]
macro_rules! impl_archive_file_error {
    ($error:ty $(, kept: $kept:ident)* $(,)?) => {
        impl $error {
            /// This error of reading the file at `path`, naming the file: an
            /// I/O error as `IoPath` and any other as `InFile`. An error that
            /// names its file already, or that is not about the file, is
            /// returned as it is.
            ///
            /// The readers of a path return their errors through this, so a
            /// caller prints such an error without adding the path. A caller
            /// that finds a problem of its own in a file it read passes it
            /// through this too.
            pub fn in_file(self, path: &::std::path::Path) -> Self {
                match self {
                    Self::IoPath { .. } | Self::InFile { .. } $(| Self::$kept { .. })* => self,
                    Self::Io(source) => Self::IoPath {
                        operation: "Failed to read file",
                        path: path.to_path_buf(),
                        source,
                    },
                    other => Self::InFile {
                        path: path.to_path_buf(),
                        source: ::std::boxed::Box::new(other),
                    },
                }
            }
        }

        impl $crate::ArchiveFileError for $error {
            fn from_file_io(
                operation: &'static str,
                path: &::std::path::Path,
                source: ::std::io::Error,
            ) -> Self {
                Self::IoPath {
                    operation,
                    path: path.to_path_buf(),
                    source,
                }
            }

            fn in_file(self, path: &::std::path::Path) -> Self {
                // The enum's own method, which a path call finds first.
                <$error>::in_file(self, path)
            }
        }
    };
}

#[cfg(test)]
mod tests;
