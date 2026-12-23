# Findings: fix-1220-25-matches-kdf-unique-names

A finding made while making the `.matches` and `.kdf` formats refuse a
repeated image name, on branch `fix-1220-25-matches-kdf-unique-names`, outside
that change.

## Hygiene

**`sfm solve` given an image twice fails with an SQLite error**

- **Location:** [`src/sfmtool/_commands/solve.py`](../src/sfmtool/_commands/solve.py),
  its `expand_paths` call; `expand_paths` in
  [`src/sfmtool/_filenames.py`](../src/sfmtool/_filenames.py).
- **Problem:** `expand_paths` lists a file once for each path that names it, so
  `sfm solve -i images images/a.jpg` hands the solve `a.jpg` twice and fails
  with `Error: [database_sqlite.cc:1296] SQLite error: constraint failed`,
  which names neither the image nor the cause. Confirmed by running it on four
  seoul_bull images. `sfm match` matches such an image once.
- **Proposed fix:** Keep each file once in `sfm solve` as `sfm match` does, or
  in `expand_paths` itself after checking what its other callers (`sift`,
  `motion`, `pick-images`, `ws`) do with a repeat.
- **Effort:** Small.
- **Risk:** Low.
