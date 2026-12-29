// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn the_length_limit_counts_characters_and_not_bytes() {
    for character in ['a', 'é', '正', '🏠'] {
        let longest = character.to_string().repeat(512);
        assert_eq!(validate_stored_label(&longest), Ok(()), "{character}");
        let error = validate_stored_label(&format!("{longest}{character}")).unwrap_err();
        assert_eq!(error, StoredLabelError::TooLong { characters: 513 });
        assert_eq!(
            error.to_string(),
            "a label has at most 512 characters, and this one has 513"
        );
    }
}

#[test]
fn a_blank_label_is_refused() {
    // U+3000 and U+2028 are white space, so a label of them alone is blank.
    for blank in ["", " ", " \t\n", "\u{3000}", "\u{2028}"] {
        assert_eq!(
            validate_stored_label(blank),
            Err(StoredLabelError::Blank),
            "{blank:?}"
        );
    }
}

#[test]
fn a_control_character_or_a_line_break_is_refused_with_its_place() {
    // The characters before the refused one are two and three bytes long, so
    // the index is one of characters.
    for character in [
        '\0', '\n', '\r', '\t', '\u{1b}', '\u{7f}', '\u{85}', '\u{9f}',
    ] {
        assert_eq!(
            validate_stored_label(&format!("é正{character}x{character}")),
            Err(StoredLabelError::ControlCharacter {
                character,
                index: 2
            })
        );
    }
    for character in ['\u{2028}', '\u{2029}'] {
        assert_eq!(
            validate_stored_label(&format!("é正{character}x")),
            Err(StoredLabelError::LineBreak {
                character,
                index: 2
            })
        );
    }
    assert_eq!(
        validate_stored_label("a\0").unwrap_err().to_string(),
        "a label must not hold a control character, and this one holds U+0000 at index 1, \
         counting characters from 0"
    );
    assert_eq!(
        validate_stored_label("a\u{2028}b").unwrap_err().to_string(),
        "a label is one line of text, and this one holds the line break U+2028 at index 1, \
         counting characters from 0"
    );
}

#[test]
fn any_other_unicode_text_is_a_label() {
    // White space at the ends, a combining accent, a no-break space, a
    // joined emoji with its zero-width joiners, and right-to-left text.
    for label in [
        " paw ",
        "façade",
        "fac\u{327}ade",
        "10\u{a0}cm",
        "正面の縁",
        "👩\u{200d}🔬",
        "שלום",
    ] {
        assert_eq!(validate_stored_label(label), Ok(()), "{label:?}");
    }
}

#[test]
fn a_refused_row_quotes_a_short_escaped_start_of_the_label() {
    assert_eq!(validate_label_row("a/labels", 3, "rim"), Ok(()));
    assert_eq!(
        validate_label_row("a/labels", 3, "a\0\u{2028}b").unwrap_err(),
        "a/labels row 3 is \"a\\0\\u{2028}b\", and a label must not hold a control character, \
         and this one holds U+0000 at index 1, counting characters from 0"
    );
    let error = validate_label_row("a/labels", 0, &"🏠".repeat(200_000)).unwrap_err();
    assert_eq!(
        error,
        format!(
            "a/labels row 0 is \"{}\"..., and a label has at most 512 characters, and this one \
             has 200000",
            "🏠".repeat(40)
        )
    );
}
