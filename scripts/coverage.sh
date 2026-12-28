#!/usr/bin/env bash
# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0
#
# Generate combined Rust + Python coverage.
# Run via: pixi run -e test coverage-all
#
# Usage: coverage.sh [all|rust [PART]|python|viewer]
#   PART: bench-and-geometry-bundle-adjust, colour or rest
#
#   all     (default) the rust and python modes below
#   rust    the Rust test suite only; writes lcov.info. With a second
#           argument it runs one of three parts of that suite (see the Rust
#           tests section below): `bench-and-geometry-bundle-adjust` the tests
#           whose path contains `bench::` or `geometry::bundle_adjust::`,
#           `colour` those of the others whose path contains `colour_model::`
#           or `inconsistent_colour::`, and `rest` every other test and the
#           doctests. With none, it runs all three
#   python  the Python extension build and pytest only; writes
#           pyext-lcov.info (Rust) and python-lcov.info (Python)
#   viewer  sfm-explorer's lib tests and its windowed `ui_basic` suite, in a
#           target dir of their own; writes viewer-lcov.info. Not part of
#           `all`, because `ui_basic` needs a display and a GPU surface (see
#           the viewer section below)
#
# `rust` and `python` build different profiles: `cargo test` builds target/debug
# and `maturin develop --release` builds target/release. `cargo llvm-cov report`
# reads the objects of one profile, so each mode gets its own Rust report, and
# `all` writes all three files.
#
# CI runs `rust` and `python` as parallel jobs (test-linux-rust and
# test-linux-python in ci.yml), each uploading its own reports; Codecov merges
# the uploads for a commit. test-linux-rust is three jobs, one for each part of
# the `rust` mode. test-linux-python is three shards, each running
# this script's `python` mode with SFMTOOL_TEST_SHARD=k/3 in the environment.
# pytest and its xdist workers inherit it, and a hook in tests/conftest.py
# deselects every test module not in shard k, so each shard builds the
# extension and runs about a third of the suite. Unset, every test runs. To run
# one shard here: SFMTOOL_TEST_SHARD=2/3 bash scripts/coverage.sh python.
# The viewer-coverage job runs `viewer`, under Xvfb and lavapipe, and uploads
# its report the same way, on pushes to main only: instrumented, the two
# suites make it a 20-35 min job, so pull requests run the uninstrumented
# ui-test-linux job and carry the viewer's coverage forward (see codecov.yml).

set -euo pipefail

usage="usage: $0 [all|rust [PART]|python|viewer]; PART is
  bench-and-geometry-bundle-adjust, colour or rest"
mode=${1:-all}
part=${2:-}
case "$#/$mode/$part" in
  [01]/all/ | 1/python/ | 1/viewer/ | 1/rust/) ;;
  2/rust/bench-and-geometry-bundle-adjust | 2/rust/colour | 2/rust/rest) ;;
  *)
    echo "$usage" >&2
    exit 2
    ;;
esac

# The viewer's coverage, sfm-explorer's two test suites under instrumentation.
#
# `ui_basic` starts the `sfm-explorer` binary as a child process, drives it
# over MCP and ends it with `Child::kill`: SIGKILL on Linux, TerminateProcess
# on Windows. A killed process runs no exit handler, and the LLVM profile
# runtime writes its counters from one, so in the usual mode a killed viewer
# leaves no .profraw and the report would show none of what it ran.
# `--continuous-mode` puts `%c` in LLVM_PROFILE_FILE and builds with
# `-C llvm-args=--runtime-counter-relocation`, so the counters live in a
# memory-mapped .profraw from the start and a killed process has already
# written them. (On Windows the same is true of a test binary that exits
# through `std::process::exit`, as libtest does when a test fails.)
#
# Run it on Linux. There continuous mode cost the suites nothing measurable,
# but on Windows it slowed the viewer so much that its demo load was 2% done
# after 37 s, and most `ui_basic` tests ran out of their 30 s budgets.
#
# The run gets its own target dir. cargo does not fingerprint the flags
# llvm-cov's RUSTC_WRAPPER adds, so objects built without counter relocation,
# by the other modes or by a plain build, would look fresh here and keep their
# counters out of the file, and this mode's objects would look fresh to them.
#
# RAYON_NUM_THREADS is left alone here, unlike in the other modes (see below):
# some of sfm-explorer's code sizes its work by the rayon pool, and two of the
# mipmap-build lib tests check chunks of two photographs, which a one-thread
# pool never makes, so they fail with RAYON_NUM_THREADS=1 even uninstrumented.
#
# Both suites run with `--features ui-tests`, so they share one build of the
# crate's library and its dependencies; the lib tests do not depend on it.
if [ "$mode" = viewer ]; then
  export CARGO_TARGET_DIR="$PWD/target/llvm-cov-viewer"
  eval "$(cargo llvm-cov show-env --sh --continuous-mode)"
  cargo llvm-cov clean --profraw-only
  cargo test -p sfm-explorer --features ui-tests --lib
  # The `ui-test` task's command. The wrapper starts Xvfb on a headless Linux
  # box and only runs the command anywhere else.
  bash scripts/display_env.sh cargo test -p sfm-explorer --features ui-tests \
    --test ui_basic -- --test-threads=1 --nocapture
  echo ""
  cargo llvm-cov report --lcov --output-path viewer-lcov.info
  echo "Viewer coverage written to viewer-lcov.info"
  exit 0
fi

# Set up LLVM coverage environment
eval "$(cargo llvm-cov show-env --sh)"

# Clear stale coverage counters from prior runs, but keep compiled artifacts
# so a restored build cache (CI) or an incremental local build stays warm.
cargo llvm-cov clean --workspace --profraw-only

# Build the Python extension with coverage instrumentation.
# --release so the Rust kernels run at shipping speed (a debug build is ~10-15x
# slower); instrument-coverage still emits valid region mapping under release,
# though optimization/inlining can make Rust-side line coverage slightly coarser.
# --group test: with no --group, maturin also pip-installs pyproject.toml's `dev`
# group (ipython and its dependencies), which the tests do not use. The `test`
# group's pytest and ruff are already in the pixi environment.
if [ "$mode" != rust ]; then
  maturin develop --release --group test
fi

# Rayon is a *loss* under coverage instrumentation, so both test phases below run
# it single-threaded. `-C instrument-coverage` gives every coverage region one
# non-atomic counter in a process-wide `__llvm_prf_cnts` section; the number of
# increments is fixed by the data, so parallelism does not divide the counter
# traffic, it just makes several threads write the *same* address. A hot loop
# that was thread-private without coverage becomes one cache line ping-ponging
# between cores, and the parallel speedup inverts. Measured on a 4-CPU pinned
# box, holding everything else fixed:
#
#                                     RAYON=1   RAYON=4
#   sfmtool-core --lib, plain           14.8 s     9.6 s  (rayon worth 1.5x)
#   sfmtool-core --lib, instrumented    76.7 s    94.6 s  (rayon a 23% loss)
#   pytest -n 4 --cov, plain           388.4 s   302.7 s  (rayon worth 28%)
#   pytest -n 4 --cov, instrumented    851.5 s  1205.6 s  (rayon a 42% loss)
#
# Nothing is given up. Coverage is unaffected -- thread count does not change
# which regions execute, and the one place this workspace branches on rayon
# state (`warp_map::parallelize_rows`) keys off
# `rayon::current_thread_index().is_none()`, i.e. *where* the caller runs rather
# than how wide the pool is, so both of its arms stay reachable. Wall-clock
# parallelism is not given up either: both phases keep their task parallelism
# (cargo's test threads, xdist's workers), which already fills the runner's
# cores, and the `test-os` jobs run these same two suites uninstrumented at full
# rayon width on every PR.
#
# This is scoped to the instrumented run. `pixi run test-rust` is left alone:
# the numbers above are for the 4-core CI shape, and a many-core dev box was not
# measured.
export RAYON_NUM_THREADS=1

# Run Rust tests (generates Rust-side coverage).
#
# sfm-explorer stays out of this run and gets the `viewer` mode's instead. That
# mode needs a display for `ui_basic` and continuous-mode counters for the
# viewer processes `ui_basic` kills, which this run has no use for, and
# building the viewer here would put the wgpu/egui/winit tree into this
# job's build and cache as well. The target dirs must stay *uniformly*
# instrumented: cargo does not fingerprint llvm-cov's RUSTC_WRAPPER, so
# objects built with other flags beside these would look fresh, survive into
# the shared CI cache and silently degrade the next run's coverage. That is
# why `viewer` builds in a target dir of its own rather than adding a second
# invocation here.
#
# The three parts of the `rust` mode let CI run the suite on three machines
# (the test-linux-rust jobs in ci.yml). Most of its time is sfmtool-core's lib
# tests, so the parts divide those by module (test-linux-rust in ci.yml gives
# the measurements).
#
# Every test runs in exactly one part. libtest's filters pick the tests whose
# path contains one of the given strings, and its `--skip` drops tests by the
# same substring match. A path can contain strings of both lists, as a
# `colour_model::` module under `bench::` would, so `colour` also skips
# `bench_filters`, and such a test runs in the bench part alone. `rest` skips
# both lists. The arguments go to every test binary of every crate, not to
# sfmtool-core's lib alone: sfmtool-sfmr-format's `tests::colour_model::`
# tests, which take well under a second, run in `colour`.
# Only `rest` runs the doctests: a doctest's name holds its module path, so the
# filters would divide those too, and they take about 30 s in all.
#
# Every invocation selects the same packages, `--workspace --exclude
# sfm-explorer`. A narrower selection such as `-p sfmtool-core` can resolve
# features differently (see test-os-rust in ci.yml), and run after the
# workspace selection here it rebuilt every workspace crate it uses. With one
# selection all three parts build the same target dir, which CI caches once.
# `--tests --examples` is a plain `cargo test`'s target set without the
# doctests (see test-os-rust in ci.yml), and `--doc` adds them back; `--lib`
# would also build sfmtool-py's test harness, which does not link.
bench_filters=(bench:: geometry::bundle_adjust::)
colour_filters=(colour_model:: inconsistent_colour::)
packages=(--workspace --exclude sfm-explorer)
if [ "$mode" != python ]; then
  skip_bench=()
  for f in "${bench_filters[@]}"; do skip_bench+=(--skip "$f"); done
  skip_colour=()
  for f in "${colour_filters[@]}"; do skip_colour+=(--skip "$f"); done
  case "$part" in
    bench-and-geometry-bundle-adjust)
      cargo test "${packages[@]}" --tests --examples -- "${bench_filters[@]}"
      ;;
    colour)
      cargo test "${packages[@]}" --tests --examples -- \
        "${colour_filters[@]}" "${skip_bench[@]}"
      ;;
    rest)
      cargo test "${packages[@]}" --tests --examples -- \
        "${skip_bench[@]}" "${skip_colour[@]}"
      cargo test "${packages[@]}" --doc
      ;;
    *) cargo test "${packages[@]}" ;;
  esac
fi

# Run Python tests (generates Rust coverage from Python calls + Python coverage).
# Parallelize across min(4, cpu) xdist workers: the suite's wall time is set by a
# few long reconstruction/patch tests, and the runner has 4 cores with plenty of
# RAM headroom (peak ~1.4 GB per worker, measured). --dist worksteal lets an
# idle worker take tests still queued on a busy one; the default `load`
# scheduler never moves a queued test, and in a local 4-worker run it left one
# worker running the slow patch tests alone for about three and a half minutes
# while the other three sat idle.
# pytest-cov auto-detects the xdist workers and combines their coverage data at
# the end.
if [ "$mode" != rust ]; then
  workers=$(python -c 'import os; print(min(4, os.cpu_count() or 1))')
  pytest -n "$workers" --dist worksteal --cov=sfmtool --cov-report=lcov:python-lcov.info
fi

# Generate the Rust coverage reports, one per profile. Without `--release`, the
# report reads only target/debug, so it silently drops the counters pytest
# recorded in the extension, and with no target/debug at all it fails.
echo ""
if [ "$mode" != python ]; then
  cargo llvm-cov report --lcov --output-path lcov.info
  echo "Rust test coverage written to lcov.info"
fi
if [ "$mode" != rust ]; then
  cargo llvm-cov report --release --lcov --output-path pyext-lcov.info
  echo "Python extension coverage written to pyext-lcov.info (Rust) and" \
    "python-lcov.info (Python)"
fi
