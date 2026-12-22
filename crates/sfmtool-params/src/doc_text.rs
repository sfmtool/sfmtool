// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A field's doc comment as plain text, for a surface that shows no rustdoc.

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

/// The first sentence of [`plain_paragraph`].
pub(crate) fn first_sentence(doc: &str) -> String {
    let mut text = plain_paragraph(doc);
    let end = text.match_indices(". ").map(|(at, _)| at + 1).find(|&end| {
        !["e.g.", "i.e.", "vs."]
            .iter()
            .any(|a| text[..end].ends_with(a))
    });
    if let Some(end) = end {
        text.truncate(end);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::{first_sentence, plain_paragraph};

    #[test]
    fn a_doc_comment_reads_as_plain_text() {
        assert_eq!(
            plain_paragraph(
                "One of [`Self::radii`],\nin `[-1, 1]`; see [the rule](crate::rule) \
                 and [`f`](g).\n\nMore."
            ),
            "One of `radii`, in `[-1, 1]`; see the rule and `f`."
        );
        assert_eq!(plain_paragraph("An open [ bracket."), "An open [ bracket.");
        assert_eq!(
            first_sentence("A share, e.g. 0.5, of the\nside. 3."),
            "A share, e.g. 0.5, of the side."
        );
        assert_eq!(first_sentence("No full stop"), "No full stop");
    }
}
