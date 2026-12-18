---
description: "Requirement that TODO checkoffs in CURSOR plans must be committed together with the file changes that complete them"
---

# Cursor Plans TODO Commit Traceability

## Requirement

TODO checkoffs in CURSOR plan files SHALL be committed together with the file changes that complete those TODOs.

When files are committed together under Exception 1 in `git/commit-atomicity.md`, the TODO checkoff SHALL be in that same commit when those files complete the TODO. When the checkoff completes a different TODO, it SHALL be a separate commit.

Marking the TODO complete is `plans/plans-todo-updates.md`. When to commit is `git/commit-every-edit.md`.

## Rationale

The checkoff and the completing change in one commit show which change finished which TODO.
