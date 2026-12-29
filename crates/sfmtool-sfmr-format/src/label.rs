// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rule for a stored label: the text a person gives a row of a `.sfmr`
//! file, such as a distance measurement or an edge annotation.
//!
//! One check, [`validate_stored_label`], holds for every kind of label the
//! file stores, so the writer, the reader, the verifier and every step that
//! sets a label refuse the same text. See
//! `specs/formats/sfmr-file-format.md` § "Labels".

/// The most characters (Unicode code points) a stored label has.
pub const STORED_LABEL_MAX_CHARACTERS: usize = 512;

/// How many characters of a refused label an error quotes.
const QUOTED_CHARACTERS: usize = 40;

/// The part of the rule for a stored label that a text breaks
/// ([`validate_stored_label`]).
///
/// The message names the part and, for one character, its code point and
/// place, and never holds the label itself, which may be long or hold a
/// character that does not print.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredLabelError {
    /// The label is empty or only white space.
    Blank,
    /// The label has more than [`STORED_LABEL_MAX_CHARACTERS`] characters.
    TooLong {
        /// How many characters (Unicode code points) it has.
        characters: usize,
    },
    /// The label holds a control character (Unicode category `Cc`), such as a
    /// NUL, a newline or a tab.
    ControlCharacter {
        /// The first such character.
        character: char,
        /// Its index in the label, counted in characters from 0.
        index: usize,
    },
    /// The label holds a line separator (U+2028) or a paragraph separator
    /// (U+2029).
    LineBreak {
        /// The first such character.
        character: char,
        /// Its index in the label, counted in characters from 0.
        index: usize,
    },
}

impl std::fmt::Display for StoredLabelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            StoredLabelError::Blank => {
                write!(f, "a label must not be empty or only white space")
            }
            StoredLabelError::TooLong { characters } => write!(
                f,
                "a label has at most {STORED_LABEL_MAX_CHARACTERS} characters, and this one has \
                 {characters}"
            ),
            StoredLabelError::ControlCharacter { character, index } => write!(
                f,
                "a label must not hold a control character, and this one holds U+{:04X} at \
                 index {index}, counting characters from 0",
                u32::from(character)
            ),
            StoredLabelError::LineBreak { character, index } => write!(
                f,
                "a label is one line of text, and this one holds the line break U+{:04X} at \
                 index {index}, counting characters from 0",
                u32::from(character)
            ),
        }
    }
}

impl std::error::Error for StoredLabelError {}

/// Check that `label` is one a `.sfmr` file may store: text on one line that
/// is not empty and not only white space ([`str::trim`]), of at most
/// [`STORED_LABEL_MAX_CHARACTERS`] characters, holding no control character
/// ([`char::is_control`]), no U+2028 and no U+2029.
///
/// Any other Unicode text is a label. It is stored as given: nothing here or
/// in the writer trims, normalises or shortens it. Labels need not be unique.
///
/// # Errors
///
/// The first part of the rule the label breaks, in the order above.
///
/// ```
/// use sfmtool_sfmr_format::{validate_stored_label, StoredLabelError};
/// assert_eq!(validate_stored_label("façade 正面 🏠"), Ok(()));
/// assert_eq!(validate_stored_label("  "), Err(StoredLabelError::Blank));
/// let error = validate_stored_label("two\nlines").unwrap_err();
/// assert_eq!(error, StoredLabelError::ControlCharacter { character: '\n', index: 3 });
/// ```
pub fn validate_stored_label(label: &str) -> Result<(), StoredLabelError> {
    if label.trim().is_empty() {
        return Err(StoredLabelError::Blank);
    }
    let characters = label.chars().count();
    if characters > STORED_LABEL_MAX_CHARACTERS {
        return Err(StoredLabelError::TooLong { characters });
    }
    for (index, character) in label.chars().enumerate() {
        if character.is_control() {
            return Err(StoredLabelError::ControlCharacter { character, index });
        }
        if matches!(character, '\u{2028}' | '\u{2029}') {
            return Err(StoredLabelError::LineBreak { character, index });
        }
    }
    Ok(())
}

/// Check the label at `row` of the labels entry `entry`, a path such as
/// `measurements/distance/labels`. The error names the entry and the row,
/// quotes at most the first [`QUOTED_CHARACTERS`] characters of the label,
/// escaped, and says which part of the rule it breaks.
pub(crate) fn validate_label_row(entry: &str, row: usize, label: &str) -> Result<(), String> {
    validate_stored_label(label).map_err(|error| {
        let (quoted, rest) = match label.char_indices().nth(QUOTED_CHARACTERS) {
            Some((end, _)) => (&label[..end], "..."),
            None => (label, ""),
        };
        format!("{entry} row {row} is {quoted:?}{rest}, and {error}")
    })
}

#[cfg(test)]
mod tests;
