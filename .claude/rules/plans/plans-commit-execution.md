---
description: "Requirement that each edit during CURSOR plan execution is committed before the next edit"
---

# Cursor Plans Commit Requirements During Execution

## Requirement

When executing a CURSOR plan, each edit SHALL be committed before the next edit. The requirement is `git/commit-every-edit.md`.

Committing the plan file does not cover later edits. Creating a file, finishing a prompt, or finishing the plan SHALL NOT stand in for the per-edit commits.

Which files belong in one commit follows `git/commit-atomicity.md`. Checking off a TODO follows `plans/plans-todo-commits.md`. Commit message text follows `commit-template.md`.

## Rationale

A prompt or a plan is a series of edits. Each edit needs its own commit so the work is not stored as one batch after the plan file.
