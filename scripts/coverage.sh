#!/usr/bin/env bash
# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0
#
# Generate combined Rust + Python coverage.
# Run via: pixi run -e test coverage-all
#
# Usage: coverage.sh [all|rust|python]
#
#   all     (default) both halves below
#   rust    the Rust test suite only; writes lcov.info
#   python  the Python extension build and pytest only; writes
#           pyext-lcov.info (Rust) and python-lcov.info (Python)
#
# The halves build different profiles: `cargo test` builds target/debug and
# `maturin develop --release` builds target/release. `cargo llvm-cov report`
# reads the objects of one profile, so each half gets its own Rust report, and
# `all` writes all three files.
#
# CI runs `rust` and `python` as parallel jobs (test-linux-rust and
# test-linux-python in ci.yml), each uploading its own reports; Codecov merges
# the uploads for a commit. test-linux-python is three shards, each running
# this script's `python` mode with SFMTOOL_TEST_SHARD=k/3 in the environment.
# pytest and its xdist workers inherit it, and a hook in tests/conftest.py
# deselects every test module not in shard k, so each shard builds the
# extension and runs about a third of the suite. Unset, every test runs. To run
# one shard here: SFMTOOL_TEST_SHARD=2/3 bash scripts/coverage.sh python.

set -euo pipefail

mode=${1:-all}
case "$mode" in
  all | rust | python) ;;
  *)
    echo "usage: $0 [all|rust|python]" >&2
    exit 2
    ;;
esac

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
# sfm-explorer stays out. Its windowed `ui_basic` suite is not the reason: that
# sits behind the crate's non-default `ui-tests` feature, so a plain
# `cargo test --workspace` skips it anyway. The reasons are that instrumenting
# the whole wgpu/egui/winit tree is a large build for a GUI crate whose line
# coverage the report does not chase, and that this target dir must stay
# *uniformly* instrumented: cargo does not fingerprint llvm-cov's
# RUSTC_WRAPPER, so objects from an uninstrumented pass beside this one would
# look fresh, survive into the shared CI cache and silently degrade the next
# run's coverage. So the lib tests do not run here under a second invocation;
# they run uninstrumented in `test-os-rust`. Locally, use
# `cargo test -p sfm-explorer --lib`, or just `cargo test --workspace`.
if [ "$mode" != python ]; then
  cargo test --workspace --exclude sfm-explorer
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
