// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use super::*;

#[derive(Debug)]
enum TestError {
    Io(std::io::Error),
    IoPath {
        operation: &'static str,
        path: PathBuf,
        source: std::io::Error,
    },
    InFile {
        path: PathBuf,
        source: Box<TestError>,
    },
    Zip(#[allow(dead_code)] zip::result::ZipError),
    Json(#[allow(dead_code)] serde_json::Error),
    InvalidFormat(String),
    ShapeMismatch(#[allow(dead_code)] String),
    Cancelled,
}
crate::impl_from_archive_io_error!(TestError);
crate::impl_archive_file_error!(TestError, kept: Cancelled);

/// The kinds of error a reader gives, each through [`with_file`] on a file that
/// opens: an I/O error keeps its kind, another goes inside `InFile`, and a kept
/// variant and an error that names a file come back as they were.
#[test]
fn an_error_of_the_read_names_the_file_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.my");
    std::fs::write(&path, b"").unwrap();
    let raised = |e: TestError| with_file::<(), _>(&path, |_| Err(e)).unwrap_err();

    let io = raised(TestError::Io(std::io::ErrorKind::UnexpectedEof.into()));
    assert!(
        matches!(&io, TestError::IoPath { operation: "Failed to read file", path: named, source }
            if *named == path && source.kind() == std::io::ErrorKind::UnexpectedEof),
        "{io:?}"
    );
    let rule = raised(TestError::InvalidFormat("x".into()));
    assert!(
        matches!(&rule, TestError::InFile { path: named, source }
            if *named == path && matches!(&**source, TestError::InvalidFormat(m) if m == "x")),
        "{rule:?}"
    );
    let other = PathBuf::from("other.my");
    let named = raised(TestError::InvalidFormat("x".into()).in_file(&other));
    assert!(
        matches!(&named, TestError::InFile { path, source }
            if *path == other && matches!(**source, TestError::InvalidFormat(_))),
        "{named:?}"
    );
    assert!(matches!(raised(TestError::Cancelled), TestError::Cancelled));
}

/// A missing file and one that is not an archive never reach the read, and
/// are named too.
#[test]
fn a_file_that_does_not_open_as_an_archive_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let open = |path: &Path| {
        with_archive::<(), TestError>(path, |_| panic!("there is no archive to read")).unwrap_err()
    };

    let missing = dir.path().join("missing.my");
    let e = open(&missing);
    assert!(
        matches!(&e, TestError::IoPath { operation: "Failed to open file", path, source }
            if *path == missing && source.kind() == std::io::ErrorKind::NotFound),
        "{e:?}"
    );
    let not_a_zip = dir.path().join("not_a_zip.my");
    std::fs::write(&not_a_zip, b"not a zip").unwrap();
    let e = open(&not_a_zip);
    assert!(
        matches!(&e, TestError::InFile { path, source }
            if *path == not_a_zip && matches!(**source, TestError::Zip(_))),
        "{e:?}"
    );
}
