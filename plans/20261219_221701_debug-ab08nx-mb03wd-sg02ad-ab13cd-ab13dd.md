# Debug ab08nx, mb03wd, sg02ad, ab13cd and ab13dd

Resolve the five known-mismatch cases left open by plans/20261219_211924_check-known-mismatches.md.

## Assumed answers
1. The Fortran reference is the oracle unless an independent check shows it wrong.
2. Debug with gdb on the compare test binary, stepping both sides to the first divergence.
3. Reproducers: ab08nx n=17 seed=2, mb03wd n=3 seed=10, sg02ad n=64 seeds 4 and 8, ab13cd n=3 seed=8, ab13dd n=2 seed=11.
4. Fix: pass the 20-seed comparison with RLICOT_REF_KNOWN=1, then drop the note.
5. Port bugs are fixed in src/; shared callees are fixed where they live.
6. Legitimately non-unique results are canonicalized in the case, with the reason.
7. Tolerances change only with gdb evidence of conditioning.
8. A case not resolved keeps a note with the verified first divergence.
9. Each fix is its own commit with its TODO checkoff.
10. docs/rel_error.csv and README are refreshed at the end.

## TODOs
- [x] Save this plan to plans/
- [x] ab08nx
- [x] mb03wd
- [x] sg02ad
- [x] ab13cd
- [x] ab13dd
- [ ] Refresh docs/rel_error.csv and README
