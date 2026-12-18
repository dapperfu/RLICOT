---
description: "General rule that all git commits must be atomic and on single files, with specific exceptions"
---

# Git Commit Atomicity

## Requirement

ALL git commits SHALL be atomic and on single files UNLESS one of the following exceptions applies:

### Exception 1: Header and Implementation Files

Header files (`.h`, `.hpp`) and their corresponding implementation files (`.c`, `.cpp`) SHALL be committed together. These files cannot compile independently and MUST be kept in sync to maintain build integrity.

### Exception 1a: Test Files and Code Fixes

When a test file fails and code changes are made to fix the test, the test file and the file that was changed to fix the test SHALL be committed together. This ensures the test and its fix are kept in sync and the test suite remains passing.

### Exception 1b: Other Tightly Coupled Files

When 2 or more files are tightly coupled and must change together atomically to maintain build integrity, they SHALL be committed together. Examples include:
- Schema and migration files
- Configuration files and their corresponding code that depends on them
- Interface definitions and their implementations

### Exception 2: Requirements Documents Precede Source Code

Requirements document changes (e.g., `.sdoc` files) SHALL be committed separately and before the source, test, or verification commits that implement or verify them. SHALL NOT combine introduction or semantic change of a requirement with the product code that implements it in the same commit. Traceability is preserved by the `Requirements:` line in the later implementation commit (`commit-template.md`).

### Exception 2a: TODO Checkoff Traceability

Checking off a TODO in a CURSOR plan file follows `plans/plans-execution.md`.

### Exception 3: Atomic Feature Implementation

When implementing a feature that requires changes across multiple files that must be kept in sync (e.g., API changes requiring both client and server updates, or database schema changes requiring both migration and model updates), these files SHALL be committed together if they cannot be independently built or tested.

A plan, a Build, a prompt, or a TODO list SHALL NOT be treated as this exception. Files share a commit only when they cannot be built or tested independently. Every other edit is committed on its own before the next edit, per `git/commit-every-edit.md`.

## Rationale

Atomic commits on single files provide:
- Clear git history with granular change tracking
- Easier rollback of specific changes
- Better code review with focused diffs
- Accurate token usage tracking per file
- Simpler debugging by isolating changes

The exceptions ensure:
- Build integrity is maintained (tightly coupled files compile together)
- Requirements traceability is preserved (requirements documents and TODO checkoffs linked to code)
- Feature completeness is maintained (related changes stay together)

## Integration

This rule is referenced by:
- `git/commit-every-edit.md` - when each edit is committed
- `plans/plans-execution.md` - TODO checkoffs during plan execution
