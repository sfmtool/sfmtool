# Findings from the CI actions update and the pixi pin

Findings recorded while making the change on the branch
`ci-actions-and-pixi-pin`, which pins the pixi that CI installs and updates
the setup-pixi action. They are outside that change.

## Hygiene

**`pixi.toml` uses the deprecated `platform` field, so pixi 0.86.0 prints three warnings per command**
- Location: `pixi.toml`, `[workspace]` `platforms`, the entries `osx-arm64-macos15`, `win-64-cuda` and `linux-64-cuda`.
- Problem: pixi 0.86.0 reports "the `platform` field is deprecated; use `subdir` instead" for each of the three entries, on every command that reads the manifest. A release that drops the field would fail to read the manifest. The new name cannot be used yet by everyone: pixi 0.84.2 refuses `subdir` ("'subdir' was not expected here"). Which release between them first takes it was not checked.
- Proposed fix: once every developer's pixi takes `subdir`, rename the field in the three entries and set `requires-pixi` in `[workspace]` to the first release that takes it, so an older pixi says what is wrong. With the rename, `pixi lock --check` of 0.86.0 finds the present `pixi.lock` up to date, so the lock file need not change.
- Effort: small. Risk: low; a developer on an older pixi has to update it.
