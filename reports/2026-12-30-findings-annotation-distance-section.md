# Findings: annotation-distance-section

Findings made while moving the `.sfmr` file's distances from
`measurements/distance/` to `annotations/distance/` (version 22), on the branch
`annotation-distance-section`, outside that change.

## Hygiene

**Core's bench calls the item for an edge an editable annotation, and the item for a distance an editable measurement**

- **Location:**
  [`crates/sfmtool-core/src/bench/annotation.rs`](../crates/sfmtool-core/src/bench/annotation.rs)
  (`AnnotationKind`, whose one variant is `Edge`; `EditableAnnotation`,
  `put_annotation`, `set_annotation_label`, `commit_annotation`,
  `delete_annotation`),
  [`crates/sfmtool-core/src/bench/measurement.rs`](../crates/sfmtool-core/src/bench/measurement.rs)
  (`MeasurementKind`, whose one variant is `Distance`; `EditableMeasurement` and
  the same steps), their bindings in
  [`crates/sfmtool-py/src/bench/`](../crates/sfmtool-py/src/bench), and the
  viewer's `StoredRowMaps` in
  [`crates/sfm-explorer/src/document.rs`](../crates/sfm-explorer/src/document.rs),
  which keeps a row map for each of the two kind types.
- **Problem:** [`specs/GLOSSARY.md`](../specs/GLOSSARY.md#annotations) defines an
  annotation as either kind, distance or edge. The stored data follows that:
  one `AnnotationsData` holds both. The bench does not: `AnnotationKind::ALL`
  lists the edge alone and `sfmtool.bench.put_annotation` refuses the kind
  `"distance"`. The glossary states this as the one narrower use of the word. The
  viewer has an `AnnotationKind` of its own with both kinds and converts.
- **Proposed fix:** A design decision for the maintainer: one editable item whose
  body is a distance or an edge, with one kind enum and one set of the steps both
  have (put, label, commit, delete), or two items named for their kinds. A rename
  alone leaves a kind enum with one variant beside each item. Either choice
  changes the public names of `sfmtool.bench`.
- **Effort:** Medium.
- **Risk:** Medium: both items' commits, bindings and viewer calls change.

**`write_sfmr` and `SfmrReconstruction.from_data` ignore a key of the dict they do not know**

> _Status (2026-12-30): **Done** — both refuse an unknown key with `ValueError`,
> at the top level and in each dict within it that has fixed keys, branch
> `write-sfmr-refuse-unknown-keys`._

- **Location:**
  [`crates/sfmtool-py/src/fileio/sfmr.rs`](../crates/sfmtool-py/src/fileio/sfmr.rs)
  (`parse_sfmr_data_from_dict`, which both call).
- **Problem:** The function reads the keys it knows and does not look at the
  others, so a misspelled or renamed optional key is lost with no error. A
  script written before version 22 that passes its distances as
  `data["measurements"]` writes a valid file with no distances. The keywords of
  `clone_with_changes` and the kinds and columns within `annotations` are
  checked: an unknown one of those is refused.
- **Proposed fix:** Raise `ValueError` naming each key of the dict, and of its
  `metadata`, that neither `read_sfmr` returns nor the function reads. First list
  the keys that callers in `src/`, `scripts/` and `tests/` add to the dict.
- **Effort:** Small.
- **Risk:** Low: a caller that carries keys of its own in the dict is refused.
