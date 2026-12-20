# Debug md03ad, mb03vd, mb04xd, tg01id and ab09cx

Fix the five routines that fail the 20-seed Rust vs Fortran comparison.

## Assumed answers
1. The Fortran reference is the oracle; fix the Rust port when it differs from the Fortran.
2. Debug with gdb on the compare test binary (project rule: debugger over prints).
3. Reproducers: md03ad n=1 seed=11, mb03vd n=17 seed=9, mb04xd n=17 seed=11, tg01id n=64 seed=13, ab09cx n=64 seed=8.
4. A fix must pass the compare test with 20 seeds for that routine.
5. A tolerance is changed only when gdb shows the excess is conditioning (error tracks the problem's condition), never just to pass.
6. A legitimate non-unique result gets canonicalized or a documented known_mismatch.
7. Each fix is its own commit, with its TODO checkoff.
8. Shared callees found wrong are fixed where they live and committed separately.
9. Performance is not a goal of this plan.
10. docs/rel_error.csv and README are refreshed at the end.

## TODOs
- [x] Save this plan to plans/
- [x] Fix md03ad
- [x] Fix mb04xd
- [ ] Fix mb03vd
- [ ] Fix tg01id
- [ ] Fix ab09cx
- [ ] Refresh docs/rel_error.csv and README accuracy section
