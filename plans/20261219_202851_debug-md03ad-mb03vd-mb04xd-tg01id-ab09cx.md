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
- [x] Fix mb03vd
- [x] Fix tg01id
- [x] Fix ab09cx
- [ ] Refresh docs/rel_error.csv and README accuracy section

## Findings
- mb03vd, tg01id, ab09cx: pass at ae24baf (before SIMD) with the old tolerances; the raises in 8b6ed1a, 15cfad8 and a71523f (sum reordering) stand.
- mb04xd: failed before SIMD; conditioning of the shifted QR path (see p10.rs comment).
- md03ad: failed before SIMD; masking with IWARN = 2 stands, comment corrected.
