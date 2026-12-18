---
description: "Requirement that a CURSOR plan is saved to plans/ before Build, with a timestamped descriptive filename, and that plans/ is tracked in git"
---

# Cursor Plan File

## Requirement

Before any Build, the plan SHALL be saved at the project root as `plans/<YYYYMMDD_HHMMSS>_<plan name>.md`.

Build means executing the plan. No product, test, or other project change for that plan SHALL be made until this file is on disk.

The timestamp SHALL be the local time the file is first saved: `YYYYMMDD` is the 8-digit date and `HHMMSS` is the 6-digit 24-hour time, both zero-padded, with no separators inside either field. `<plan name>` SHALL be a descriptive kebab-case name.

Example: `plans/20261210_205900_upload-retry.md`.

Saving the file is a precondition of Build. It SHALL NOT be written as a TODO inside the plan. Later edits, including TODO checkoffs, SHALL stay in that same file. One plan SHALL NOT get a second timestamped file.

The `plans/` folder SHALL be tracked in git. It SHALL NOT be added to `.gitignore`.

The new plan file SHALL be its own commit, before any implementation commit for that plan. That commit SHALL contain only the plan file. Each later edit SHALL be committed on its own before the next edit, per `git/commit-every-edit.md`. Commit messages follow `commit-template.md`.

## Rationale

A timestamped file in `plans/` before Build keeps the approved plan, its name, and its later checkoffs in one reviewable place. A separate commit of that file keeps the plan distinct from the code that follows it.
