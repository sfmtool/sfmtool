# Findings: save-as-dialog-directory

Findings found while making the change on the branch `save-as-dialog-directory`
(File ▸ Save As... and Save As Minimal... open in the directory of the node's
file).

## GUI

**The SIFT index and cluster patches choosers open wherever the platform's dialog last was**

- **Location:** [`crates/sfm-explorer/src/dock.rs`](../crates/sfm-explorer/src/dock.rs),
  the `open_sift_index` (`.kdf`) and `open_cluster_patches` (`.matches`)
  handlers, each an `rfd::FileDialog` with a filter and no `set_directory`.
- **Problem:** Both pick a file that belongs to the node's workspace, yet the
  dialog opens in whatever directory the platform last used, so the user
  browses to the workspace by hand each time. Every other node-scoped dialog
  in the viewer now opens beside the node's file or a directory the session
  remembers (Save As, Save As Minimal, Save Patch, Load Patch). Not confirmed
  by running; read from the code.
- **Proposed fix:** Open both in the node's workspace directory
  (`SfmrReconstruction::workspace_dir`, the tree the feature and
  index files are written under), else the node's file's directory (`SceneNode::file_directory`), in a
  small `AppState` helper with a headless test, as `save_dialog_directory`
  does.
- **Effort:** Small.
- **Risk:** Low; only where a native dialog starts.
