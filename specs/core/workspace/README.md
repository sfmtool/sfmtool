# Workspace Core Specifications

What `sfmtool-core` loads from a workspace's files and keeps. Implemented in
`crates/sfmtool-core/src/workspace/`.

| Document | Description |
|----------|-------------|
| [workspace-cache.md](workspace-cache.md) | The workspace cache: a set of a reconstruction's images answered as the views the patch kernels take, with their photographs read through the photograph cache, the check that the files are there, and the rule for which workspace a reconstruction belongs to. |

The workspace's layout and the config files in it are specified in
[../../workspace/](../../workspace/README.md), whose readers are other files of
the same module.
