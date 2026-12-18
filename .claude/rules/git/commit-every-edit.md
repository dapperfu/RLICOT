---
description: "Every file edit is committed on its own before the next edit. A plan, prompt, or Build is not one commit."
---

# Commit Every Edit

## Requirement

Every edit SHALL be committed before the next edit begins, however the work was called. An edit is creating a file, modifying a file, or deleting a file. A user prompt, a plan, a Build, a TODO, or an agent tool does not change this.

After each edit, that file SHALL be staged and committed, with a commit message, before any other file is edited. The message follows `commit-template.md`. Which files may share one commit follows `git/commit-atomicity.md`. A file that those exceptions do not name SHALL be its own commit.

Committing `plans/` records the plan file only. That commit SHALL NOT include later implementation edits, and it SHALL NOT satisfy the commit for those edits. Each later edit SHALL still be committed before the next one.

When an edit completes one plan TODO, the checkoff of that TODO in the plan file belongs in that same commit (`plans/plans-todo-commits.md`). Other unfinished edits SHALL stay out of that commit.

A plan, a prompt, and a Build SHALL NOT be saved up and committed as one batch at the end.

## Rationale

Committing the plan and then editing freely leaves every implementation file in one later commit. A commit after each edit keeps one change per file and leaves a message on that change.
