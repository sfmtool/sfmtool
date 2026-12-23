// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A field's doc comment as plain text, for a surface that shows no rustdoc.

/// A doc comment of a schema as plain text, for a form that shows it: each
/// paragraph on one line, a blank line between two, and a rustdoc link as its
/// text.
pub fn plain_text(doc: &str) -> String {
    let paragraphs: Vec<String> = doc.split("\n\n").map(plain_paragraph).collect();
    paragraphs.join("\n\n")
}

/// The first paragraph of `doc` on one line, its rustdoc links written as
/// their text: ``[`Self::radii`]`` is `` `radii` ``.
pub(crate) fn plain_paragraph(doc: &str) -> String {
    let paragraph = doc.split("\n\n").next().unwrap_or_default();
    let mut out = String::new();
    let mut rest = paragraph;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let Some(close) = rest[open..].find(']').map(|i| open + i) else {
            rest = &rest[open..];
            break;
        };
        let text = &rest[open + 1..close];
        let after = &rest[close + 1..];
        let target = after
            .strip_prefix('(')
            .and_then(|target| target.find(')').map(|end| &target[end + 1..]));
        let code = text.len() > 1 && text.starts_with('`') && text.ends_with('`');
        rest = match target {
            Some(after_target) => {
                out.push_str(text);
                after_target
            }
            None if code => {
                out.push_str(text);
                after
            }
            // Brackets of the text itself, such as an interval.
            None => {
                out.push_str(&rest[open..=close]);
                after
            }
        };
    }
    out.push_str(rest);
    let words: Vec<&str> = out.split_whitespace().collect();
    words.join(" ").replace("`Self::", "`")
}

/// The first sentence of `paragraph`: up to the first full stop, question mark
/// or exclamation mark that a space and a capital letter or a code span
/// follow, so that neither `0.5` nor `e.g. this` ends one.
pub(crate) fn first_sentence(paragraph: &str) -> &str {
    let ends = |i: usize| {
        let mut after = paragraph[i + 1..].chars();
        after.next() == Some(' ') && after.next().is_some_and(|c| c.is_uppercase() || c == '`')
    };
    (paragraph.match_indices(['.', '?', '!']))
        .find(|(i, _)| ends(*i))
        .map_or(paragraph, |(i, _)| &paragraph[..=i])
}

#[cfg(test)]
mod tests {
    use super::{first_sentence, plain_paragraph, plain_text};

    #[test]
    fn a_first_sentence_ends_where_the_next_begins() {
        for (paragraph, first) in [
            (
                "The fit, at 0.5 px, e.g. here. The rest.",
                "The fit, at 0.5 px, e.g. here.",
            ),
            ("One. `Two` follows.", "One."),
            ("Only one.", "Only one."),
            ("No stop", "No stop"),
            ("", ""),
        ] {
            assert_eq!(first_sentence(paragraph), first);
        }
    }

    #[test]
    fn a_doc_comment_reads_as_plain_text() {
        assert_eq!(
            plain_paragraph(
                "One of [`Self::radii`],\nin `[-1, 1]`; see [the rule](crate::rule) \
                 and [`f`](g).\n\nMore."
            ),
            "One of `radii`, in `[-1, 1]`; see the rule and `f`."
        );
        assert_eq!(
            plain_text("One\nline.\n\nTwo [`g`](f)."),
            "One line.\n\nTwo `g`."
        );
        assert_eq!(plain_paragraph("An open [ bracket."), "An open [ bracket.");
    }
}
