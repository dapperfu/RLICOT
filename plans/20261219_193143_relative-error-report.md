# Relative error report

Record the observed Rust vs Fortran relative error per routine and show the five worst in the README.

## Assumed answers
1. Metric: max over outputs of max|rust - fortran| / max(max|fortran|, 1), the same scale `compare` uses.
2. Worst case over all sizes and seeds, not the mean.
3. Sizes: the comparison sizes 0, 1, 2, 3, 5, 17, 64.
4. Seeds: 5 by default (`RLICOT_REF_SEEDS` overrides).
5. Status mismatches and non-finite differences are reported as `inf`.
6. `known_mismatch` cases are listed as skipped, not measured.
7. Integer outputs are excluded from the metric (they are compared exactly by the existing test).
8. Output is `docs/rel_error.csv`, sorted worst first.
9. The measurement is an `#[ignore]` test so the normal suite is unchanged.
10. README shows the 5 worst routines and links the CSV for all.

## TODOs
- [x] Save this plan to plans/
- [x] Add `rel_error` to rlicot-ref/src/lib.rs
- [ ] Add rlicot-ref/tests/rel_error.rs writing docs/rel_error.csv
- [ ] Generate docs/rel_error.csv
- [ ] Add the five worst to README.md
