// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The workspace cache in the context of a run: the node's one, which a look
//! for its SIFT index and *Build Index Files* use.

use std::sync::atomic::{AtomicUsize, Ordering};

use sfmtool_core::workspace::cache::WorkspaceCache;
use sfmtool_ops::{DynRun, ObjectValue, OpMeta, OpReads, Port};
use sfmtool_params::Schema;

use super::*;

/// The prune, noting which cache its last run was handed, by [`address`].
struct NotesTheCache {
    workspace_dir: AtomicUsize,
}

/// Where `cache` holds its workspace directory, which its clones share, so that
/// it says which of the caches alive at one time this is. An empty path has no
/// memory of its own and says nothing.
fn address(cache: &WorkspaceCache) -> usize {
    let workspace_dir = cache.workspace_dir();
    assert!(!workspace_dir.as_os_str().is_empty());
    std::ptr::from_ref(workspace_dir).addr()
}

impl DynOp for NotesTheCache {
    fn id(&self) -> &'static str {
        PRUNE.id()
    }

    fn meta(&self) -> OpMeta {
        PRUNE.meta()
    }

    fn params_schema(&self) -> Schema {
        PRUNE.params_schema()
    }

    fn values_schema(&self) -> Schema {
        PRUNE.values_schema()
    }

    fn inputs(&self) -> &'static [Port] {
        PRUNE.inputs()
    }

    fn outputs(&self) -> &'static [Port] {
        PRUNE.outputs()
    }

    fn reads(&self) -> OpReads {
        PRUNE.reads()
    }

    fn run_reads(&self, params: &Value) -> Result<OpReads, OpError> {
        PRUNE.run_reads(params)
    }

    fn check_params(&self, params: &Value) -> Result<(), OpError> {
        PRUNE.check_params(params)
    }

    fn check(&self, inputs: &[ObjectValue], params: &Value) -> Result<(), OpError> {
        PRUNE.check(inputs, params)
    }

    fn run(
        &self,
        inputs: &[ObjectValue],
        params: &Value,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<DynRun, OpError> {
        (self.workspace_dir).store(address(ctx.cache), Ordering::Relaxed);
        PRUNE.run(inputs, params, ctx, progress)
    }
}

/// A run is handed the one cache the state keeps for the node's workspace, also
/// where the op reads no file, and the next run is handed the same one.
#[test]
fn a_run_receives_the_one_cache_of_the_node_s_workspace() {
    static OP: NotesTheCache = NotesTheCache {
        workspace_dir: AtomicUsize::new(0),
    };
    let workspace = tempfile::tempdir().expect("a temporary directory");
    let mut node = prunable_node("/runs/run_a.sfmr");
    node.recon_mut().workspace_dir = workspace.path().to_path_buf();
    let mut state = AppState::new();
    state.append_node(node);
    let id = state.scene[0].id;
    // Held through the runs, so no other cache can have its address.
    let kept = state.workspace_cache(workspace.path());
    for _ in 0..2 {
        OP.workspace_dir.store(0, Ordering::Relaxed);
        (state.start_op(id, &ConfiguredOp::at_defaults(&OP))).expect("the prune runs");
        state.finish_background_tasks();
        assert_eq!(OP.workspace_dir.load(Ordering::Relaxed), address(&kept));
        assert_eq!(state.workspace_caches.borrow().len(), 1);
    }
}
