# Workspace Core Specifications

What `sfmtool-core` loads from a workspace's files and keeps. Implemented in
`crates/sfmtool-core/src/workspace/`.

| Document | Description |
|----------|-------------|
| [workspace-cache.md](workspace-cache.md) | The workspace cache: a set of a reconstruction's images answered as the views the patch kernels take, with their photographs read through the photograph cache, the check that the files are there, and the rule for which workspace a reconstruction belongs to. |

The run that deletes the unused files of a workspace's cache directories,
`clean_workspace`, and the one that upgrades its files, `upgrade_workspace`, are
specified with their commands, in
[ws-clean-command.md](../../cli/workspace/ws-clean-command.md#interface) and
[ws-upgrade-command.md](../../cli/workspace/ws-upgrade-command.md#interface).

The workspace's layout and the config files in it are specified in
[../../workspace/](../../workspace/README.md), whose readers are other files of
the same module.
