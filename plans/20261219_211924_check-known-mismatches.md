# Check the 16 known-mismatch comparison cases

Find which `known_mismatch` notes in rlicot-ref/src/cases are stale and which are real port bugs, and fix them.

## Assumed answers
1. Add `RLICOT_REF_KNOWN=1` to tests/compare.rs so skipped cases can be run without editing them.
2. Triage each of the 16 with 20 seeds.
3. A case that passes with 20 seeds has its note removed.
4. A failing case is debugged with gdb against the Fortran (debugger over prints).
5. A real port bug is fixed in src/ and the note removed.
6. A legitimate non-unique result is canonicalized in the case, with the reason.
7. Tolerances widen only with gdb evidence of conditioning.
8. A case that cannot be resolved keeps a note that states the verified cause.
9. Each fix is its own commit with its TODO checkoff.
10. docs/rel_error.csv and README are refreshed at the end.

## TODOs
- [x] Save this plan to plans/
- [x] Add RLICOT_REF_KNOWN switch to tests/compare.rs
- [x] Triage all 16 with 20 seeds
- [x] Resolve each failing case
- [x] Refresh docs/rel_error.csv and README

## Triage (20 seeds)
- Pass, note stale: mb03qd, mb04iy.
- Fail: ab07nd, ab08nx, ab13cd, ab13dd, bb01ad, mb02hd, mb03rd, mb03wd, mb04dy, mc01td, nf01bs, sb02ms, sg02ad, tb01td.

## Resolution
- Stale notes removed: mb03qd, mb04iy.
- Port bugs fixed: bb01ad (.1D7 read as 1e7), ab07nd (DNORM after DGETRF), sb02ms (DLAPY2), mc01td (DRSCL), mb04dy and tb01td (LAPACK 3.12 DGEBAL), mb03rd (SC carried across blocks), mb02hd (signed LENL).
- Fortran side wrong, note rewritten: nf01bs (ST = 0, BSM = BSN; hand QR matches Rust).
- Still open, notes confirmed accurate: ab08nx, ab13cd, ab13dd, mb03wd, sg02ad.
- mb04iy: note removal was premature; the empty-reflector panic was reachable in the full run and is fixed in a78427e.
