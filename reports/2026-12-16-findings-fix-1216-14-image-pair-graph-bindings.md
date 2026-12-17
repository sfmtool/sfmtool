# Findings from branch `fix-1216-14-image-pair-graph-bindings`

Findings made while having the image-pair-graph bindings take the
reconstruction and removing the Python copies of bindings, on branch
`fix-1216-14-image-pair-graph-bindings`, outside that change.

## Hygiene

**`compute_camera_directions` is a Python copy of the core function of the same name**
- Location: `src/sfmtool/_image_pair_graph.py`, `compute_camera_directions`; core `crates/sfmtool-core/src/analysis/image_pair_graph.rs`, `compute_camera_directions`. Called by `src/sfmtool/analyze/images.py:330` and by `tests/test_analyze_modules.py` and `tests/xform/test_infinity_points.py`.
- Problem: the Python function loops over the images, builds each rotation through `RotQuaternion` and takes `-R_world_from_cam[:, 2]`, the computation core `compute_camera_directions` makes from the same quaternions, which no binding exposes. With the pair wrappers gone it is most of what `_image_pair_graph.py` holds. [Logic lives in Rust, not in Python wrappers](../specs/STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers).
- Proposed fix: bind core `compute_camera_directions` (taking the `(N, 4)` quaternions or the reconstruction) in `sfmtool.analysis`, have `analyze/images.py` and the tests call it, and delete the Python copy; move `_has_valid_depth_statistics` beside its two callers in `analyze/`, leaving `_image_pair_graph.py` empty and deleted.
- Effort: low.
- Risk: low — the sign convention is locked by the core `camera_direction_sign_*` tests.

**`xxhash` is a runtime dependency that only tests and a script use**
- Location: `pyproject.toml` `dependencies` (`"xxhash>=3.4"`), `pixi.toml` (`xxhash = ">=3.4"`); users `tests/rust_bindings/fileio/test_sfmr_io_rust_bindings.py`, `tests/rust_bindings/reconstruction/test_demo_scene_rust_bindings.py`, `tests/rust_bindings/sift/test_xxh128_of_file_rust_bindings.py`, `scripts/measure_edit_costs.py`.
- Problem: the package's one use of `xxhash`, the Python `sfmtool.sift.file.xxh128_of_file`, is replaced on this branch by the binding of core `xxh128_of_file`, so no module under `src/sfmtool/` imports it, yet every install of `sfmtool` still pulls it in.
- Proposed fix: move `xxhash` from the package dependencies to the `test` feature in `pixi.toml` (the script already skips without it), and update `pixi.lock`.
- Effort: low.
- Risk: low.
