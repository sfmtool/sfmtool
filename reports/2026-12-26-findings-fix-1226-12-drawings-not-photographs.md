# Findings from fix-1226-12-drawings-not-photographs

Findings made while leaving the drawings of `sfm sift --draw` out of every
search for photographs, on branch `fix-1226-12-drawings-not-photographs`. They
are outside that change.

## Hygiene

**On Windows `sfm camrig create` cannot be given a quoted pattern that matches files**

- **Location:** `create` in
  [`src/sfmtool/_commands/camrig.py`](../src/sfmtool/_commands/camrig.py), and
  the entry point in [`src/sfmtool/cli.py`](../src/sfmtool/cli.py).
- **Problem:** Click expands wildcards in the command line itself on Windows
  (`windows_expand_args`, on by default), quoted or not. Run from the rig root,
  `sfm camrig create 'near/*.jpg' near.camrig` therefore receives the matched
  files in place of the pattern and stops with `Got unexpected extra
  arguments`. The example `sfm camrig create 'images/*' my_images.camrig` in
  [camrig-command.md](../specs/cli/workspace/camrig-command.md) is of this form.
  Confirmed by running it. The command works from a directory where the pattern
  matches nothing. `--pattern` of `sfm camrig cp` and `sfm estimate-intrinsics`,
  and a `-r` value, are expanded by the same code; not confirmed by running.
- **Proposed fix:** Pass `windows_expand_args=False` for the program and expand
  wildcards only in the arguments that are lists of paths, or decide that the
  shell alone expands them.
- **Effort:** Small to medium: `sfm sift images/*.jpg` in a Windows shell that
  does not expand wildcards depends on Click doing so.
- **Risk:** Medium, for that reason.
