// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rule an image name obeys, and the order image names are sorted in.
//!
//! `.sfmr`, `.matches` and `.kdf` each store the images they cover as a list of
//! paths relative to the workspace directory, and a reader joins each one to
//! the workspace it resolves. The rule is here once so that every format
//! refuses the same names, on write and on read, and a name one format accepts
//! is one the others accept.
//!
//! The image name order ([`compare_image_names`], [`image_name_order`]) is the
//! order every code path that sorts image names by name puts them in. It
//! compares file numbers by value, so a video's frames keep their sequence
//! when the numbers outgrow their zero padding: `frame_9999.jpg` comes before
//! `frame_10000.jpg`. It reads a name's file number by [`file_number_span`],
//! the rule the commands that select images by number use, and splits a name
//! into the parts it compares by [`image_name_parts`], which a caller that
//! groups names by those parts, such as the sequence an image belongs to,
//! reads them through.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::ops::Range;

/// Check that `name` is an image name: a path relative to the workspace
/// directory that names a file inside it, written the same way on every
/// platform.
///
/// An image name is not empty, and:
///
/// - it separates its components with `/`, and holds no `\`;
/// - it does not start with `/`, so it is not absolute and has no UNC prefix
///   (`//server/share`);
/// - it does not start with an ASCII letter followed by `:`, the Windows drive
///   prefix (`C:`, `C:/x.jpg`, `C:x.jpg`), which makes a path absolute or
///   relative to another drive's current directory;
/// - every component is non-empty and is neither `.` nor `..`, so it has no
///   leading, trailing or doubled `/` and cannot climb out of the workspace;
/// - it holds no control character (Unicode category `Cc`: U+0000 to U+001F
///   and U+007F to U+009F). An operating system ends a path at U+0000, and
///   Windows refuses U+0001 to U+001F in a file name, so a name holding one
///   would not name the file it spells on every platform.
///
/// Nothing else is refused. A colon after the first component's second
/// character, a space or a non-ASCII character is part of a valid file name on
/// at least one platform, and stays inside the workspace on all of them. The
/// check does not change a name: a name that fails it is an error, not a name
/// to be rewritten.
///
/// Returns the reason a name is refused; [`validate_image_names`] adds the
/// name and its index.
///
/// # Example
///
/// ```
/// use sfmtool_archive_io::validate_image_name;
/// assert!(validate_image_name("frames/DSC_0001.JPG").is_ok());
/// assert!(validate_image_name("../outside.jpg").is_err());
/// ```
pub fn validate_image_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("it is empty".to_string());
    }
    if let Some(c) = name.chars().find(|c| c.is_control()) {
        return Err(format!(
            "it holds the control character U+{:04X}",
            u32::from(c)
        ));
    }
    if name.contains('\\') {
        return Err("it holds a '\\'; an image name separates its components with '/'".into());
    }
    if name.starts_with('/') {
        return Err("it starts with '/', so it is not relative to the workspace".into());
    }
    let bytes = name.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!(
            "it starts with the Windows drive prefix '{}', so it is not relative to the \
             workspace",
            &name[..2]
        ));
    }
    for component in name.split('/') {
        match component {
            "" => return Err("it has an empty component (a trailing or doubled '/')".to_string()),
            "." | ".." => return Err(format!("it has a '{component}' component")),
            _ => {}
        }
    }
    Ok(())
}

/// Check every name in `names` with [`validate_image_name`], stopping at the
/// first that fails, with an error that names its index and the name.
///
/// # Example
///
/// ```
/// use sfmtool_archive_io::validate_image_names;
/// let error = validate_image_names(&["a.jpg", "b//c.jpg"]).unwrap_err();
/// assert!(error.starts_with("image name 1 \"b//c.jpg\""));
/// ```
pub fn validate_image_names<S: AsRef<str>>(names: &[S]) -> Result<(), String> {
    for (index, name) in names.iter().enumerate() {
        let name = name.as_ref();
        validate_image_name(name).map_err(|reason| {
            format!(
                "image name {index} {name:?} is not a path relative to the workspace \
                 directory: {reason}"
            )
        })?;
    }
    Ok(())
}

/// Check that no name in `names` repeats an earlier one, stopping at the first
/// that does, with an error that names its index, the name and the index of
/// the earlier image of that name.
///
/// This is not part of [`validate_image_name`], which checks one name alone: a
/// format whose list holds each image once, as `.sfmr`, `.matches` and `.kdf`
/// do, calls both.
///
/// # Example
///
/// ```
/// use sfmtool_archive_io::validate_unique_image_names;
/// assert!(validate_unique_image_names(&["a.jpg", "b.jpg"]).is_ok());
/// let error = validate_unique_image_names(&["a.jpg", "b.jpg", "a.jpg"]).unwrap_err();
/// assert!(error.starts_with("image name 2 \"a.jpg\" repeats image name 0"));
/// ```
pub fn validate_unique_image_names<S: AsRef<str>>(names: &[S]) -> Result<(), String> {
    let mut first_index: HashMap<&str, usize> = HashMap::with_capacity(names.len());
    for (index, name) in names.iter().enumerate() {
        let name = name.as_ref();
        if let Some(&first) = first_index.get(name) {
            return Err(format!(
                "image name {index} {name:?} repeats image name {first}; an image appears \
                 in the list only once"
            ));
        }
        first_index.insert(name, index);
    }
    Ok(())
}

/// The byte range, in `file_name`, of the digits that are the file's number,
/// or `None` for a file with no number.
///
/// The number of a file is the ASCII digits at the end of its stem, either in
/// parentheses or directly before the end; parenthesized digits take
/// precedence, so `file123(456).jpg` has the number `456`. The stem is the
/// name up to its last `.`, or the whole name when it has no `.` or holds only
/// dots before its last one (`.hidden`, `..x`), as Python's `PurePath.stem`
/// takes it. A stem that ends in `)` has a number only when it ends in `(`,
/// one or more digits and `)` (`file().jpg` and `file(abc).jpg` have none),
/// and a stem that ends in anything else but a digit has none (`file1a.jpg`).
///
/// `file_name` is a file's name without its directory; an image name's file
/// name is its last `/`-separated component.
///
/// # Example
///
/// ```
/// use sfmtool_archive_io::file_number_span;
/// assert_eq!(file_number_span("frame_0012.jpg"), Some(6..10));
/// assert_eq!(file_number_span("Conch (12).jpg"), Some(7..9));
/// assert_eq!(file_number_span("archive.123.tar.gz"), None);
/// ```
pub fn file_number_span(file_name: &str) -> Option<Range<usize>> {
    let stem = match file_name.rfind('.') {
        Some(dot) if file_name[..dot].bytes().any(|b| b != b'.') => &file_name[..dot],
        _ => file_name,
    };
    // Where the digits that end `text` start, when it ends in a digit.
    let digits_start = |text: &str| {
        let start = text.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        (start < text.len()).then_some(start)
    };
    match stem.strip_suffix(')') {
        Some(inner) => {
            let start = digits_start(inner)?;
            inner[..start].ends_with('(').then_some(start..inner.len())
        }
        None => digits_start(stem).map(|start| start..stem.len()),
    }
}

/// An image name split at its file number: the parts the image name order
/// ([`compare_image_names`]) compares, from [`image_name_parts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageNameParts<'a> {
    /// Everything before the file number, the directories included; the whole
    /// name for a name with no file number.
    pub prefix: &'a str,
    /// The file number's digits as the name writes them, leading zeros
    /// included, or `None` for a name with no file number.
    pub number: Option<&'a str>,
    /// Everything after the file number; empty for a name with no file number.
    pub suffix: &'a str,
}

/// Split `name` at its file number: the number [`file_number_span`] finds in
/// its last `/`-separated component, its file name. The prefix is the text
/// before the number, the directories included, and the suffix the text after
/// it. A name with no file number is its own prefix, with no number and an
/// empty suffix.
///
/// The prefix, the number and the suffix, in that order, are what the image
/// name order compares, the number by its value; `prefix`, `number` and
/// `suffix` joined give `name` back.
///
/// # Example
///
/// ```
/// use sfmtool_archive_io::image_name_parts;
/// let parts = image_name_parts("walk/frame_0012.jpg");
/// assert_eq!(parts.prefix, "walk/frame_");
/// assert_eq!(parts.number, Some("0012"));
/// assert_eq!(parts.suffix, ".jpg");
/// assert_eq!(image_name_parts("walk/cover.jpg").number, None);
/// ```
pub fn image_name_parts(name: &str) -> ImageNameParts<'_> {
    let file_start = name.rfind('/').map_or(0, |slash| slash + 1);
    match file_number_span(&name[file_start..]) {
        Some(span) => {
            let (start, end) = (file_start + span.start, file_start + span.end);
            ImageNameParts {
                prefix: &name[..start],
                number: Some(&name[start..end]),
                suffix: &name[end..],
            }
        }
        None => ImageNameParts {
            prefix: name,
            number: None,
            suffix: "",
        },
    }
}

/// The parts of an image name the image name order compares, in the order it
/// compares them.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct ImageNameKey<'a> {
    /// [`ImageNameParts::prefix`].
    prefix: &'a str,
    /// The file number as its digit count and digits without leading zeros,
    /// so that comparing the pairs compares the numbers' values whatever their
    /// length; `None`, which sorts first, for a name with no file number.
    number: Option<(usize, &'a str)>,
    /// [`ImageNameParts::suffix`].
    suffix: &'a str,
    /// The whole name, which orders the names the parts above leave equal
    /// (`f_01.jpg` and `f_1.jpg`), so that the order is total.
    name: &'a str,
}

impl<'a> ImageNameKey<'a> {
    fn of(name: &'a str) -> Self {
        let parts = image_name_parts(name);
        ImageNameKey {
            prefix: parts.prefix,
            number: parts.number.map(|digits| {
                let digits = digits.trim_start_matches('0');
                (digits.len(), digits)
            }),
            suffix: parts.suffix,
            name,
        }
    }
}

/// Compare two image names in the **image name order**.
///
/// A name splits into its prefix, the text before its file number (the
/// number [`file_number_span`] finds in its last `/`-separated component, its
/// file name), the number, and its suffix, the text after the number
/// ([`image_name_parts`]). Names
/// compare by prefix, then by the number's value, then by suffix, and names
/// those leave equal (`f_01.jpg` and `f_1.jpg`) by the whole name. A name with
/// no file number is its own prefix, with no number and an empty suffix: such
/// names keep their plain order among themselves, and one sorts before every
/// numbered name whose prefix it equals (`f_` before `f_1`). Text compares by
/// Unicode code point, which is the byte order of UTF-8 and the order of
/// Python's `str` comparison.
///
/// The order is total and deterministic: two names compare equal only when
/// they are the same name. The prefix holds the directories, so the images of
/// one directory stay together, the directories in their plain order.
///
/// # Example
///
/// ```
/// use std::cmp::Ordering;
/// use sfmtool_archive_io::compare_image_names;
/// assert_eq!(compare_image_names("f_9999.jpg", "f_10000.jpg"), Ordering::Less);
/// assert_eq!(compare_image_names("a/f_2.jpg", "b/f_1.jpg"), Ordering::Less);
/// assert_eq!(compare_image_names("f_01.jpg", "f_1.jpg"), Ordering::Less);
/// ```
pub fn compare_image_names(a: &str, b: &str) -> Ordering {
    ImageNameKey::of(a).cmp(&ImageNameKey::of(b))
}

/// The indexes of `names` in the image name order ([`compare_image_names`]):
/// `names[order[0]]` is the first name in that order. Equal names keep their
/// input order.
///
/// # Example
///
/// ```
/// use sfmtool_archive_io::image_name_order;
/// let names = ["f_10000.jpg", "f_1018.jpg", "f_9999.jpg"];
/// assert_eq!(image_name_order(&names), vec![1, 2, 0]);
/// ```
pub fn image_name_order<S: AsRef<str>>(names: &[S]) -> Vec<usize> {
    let keys: Vec<ImageNameKey<'_>> = names
        .iter()
        .map(|name| ImageNameKey::of(name.as_ref()))
        .collect();
    let mut order: Vec<usize> = (0..names.len()).collect();
    order.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
    order
}

#[cfg(test)]
mod tests;
