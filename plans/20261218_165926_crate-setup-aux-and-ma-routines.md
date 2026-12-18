# Crate setup, auxiliary and MA routines

First milestone of the SLICOT Rust port (SRS-001). Backend: faer (SRS-007).
Scope of this plan: the Cargo crate, the two auxiliary routines and the
chapter M family MA (MA01AD, MA02AD..MA02HD). The MB/MC/MD families follow in
later plans.

## Questions

1. Linear algebra backend? — faer (user).
2. First milestone? — auxiliary + chapter M (user); this plan covers aux + MA.
3. Track `slicot/` in git? — Unanswered; left untracked, not touched.
4. One commit per file, or routine + its test together? — Tests live inline in
   the routine's file, so one file per commit holds both.
5. Commit identity/IDE fields? — Unanswered; follows `git/user-config.md`.
6. Matrix type in public API? — `faer::MatRef`/`MatMut` (SRS-005).
7. Index base for pivot arrays (MA02GD)? — 0-based Rust indices.
8. Error type? — `crate::Error` enum per SRS-004; MA02FD returns `Err`.
9. Fortran LSAME fallthrough (any other char = "full")? — explicit enums.
10. Callback routines DELCTG/SELECT? — plain `fn` returning `true`.
11. Reference tests? — MA routines have no `slicot/examples`; unit tests
    derived from the Fortran semantics.

## TODO

- [x] Save this plan to `plans/`
- [x] Create Cargo crate `rlicot` with faer dependency and chapter modules
- [x] Error type
- [x] Auxiliary: delctg, select
- [x] MA01AD
- [x] MA02AD..MA02HD
