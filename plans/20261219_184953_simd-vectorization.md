# SIMD vectorization of kernels and routine loops

Prompt: "Vectorize as much as possible."
Source: docs/simd-evaluation.md (58 own-loop rows, 128 kernel-bound rows).

## Questions and the answers this plan assumes

1. Reordered FP sums allowed? Yes, where the case is not `bitwise: true`. They must stay within each case's `tol_k` bound.
2. Cases with `bitwise: true` (ma02*, ud01*, sb02m*/o*, tb01xd/yd/ty, tf01od/pd, ...)? Only bit-exact changes (elementwise ops, loop interchange).
3. Intrinsics or `std::simd`? Neither. Use stable Rust: slice loops plus multi-accumulator reductions that autovectorize. Portable, no `unsafe`, no nightly.
4. FMA (`mul_add`)? No. It changes rounding and is slow without `target-cpu` flags.
5. `target-cpu=native`? No. The default target stays (SSE2 baseline) so binaries remain portable.
6. Replace hand loops with faer matmul? Only where the routine is not `bitwise`, and the sizes justify it.
7. Strided (non-unit-stride) faer views? Keep a scalar fallback. The fast path runs when `try_as_col_major` succeeds.
8. Pre-existing failures (mb04vd, mb04xd, sb08cd/dd/fd at 20 seeds)? Out of scope. The new failure set must not grow.
9. SIMD `exp`/`tanh` for nf01*? No. libm stays, for accuracy and bit parity.
10. Algorithmic slowdowns (tf01od/pd, tb01xd/yd, sb02mu)? Out of scope. This plan does SIMD only.
11. Verification? `RLICOT_REF_SEEDS=5 cargo test -p rlicot-ref --test compare`, diffed against the baseline at the same seeds, plus `cargo test`.

## TODO

- [x] Save this plan to plans/
- [x] Level 1: ddot (4-way accumulators), daxpy, dscal, dswap over slices
- [x] Level 2: dgemv transpose dot and dtrmv via shared dot kernel; dger, dsyr2, dsymv inner loops
- [x] dlarf/dlarfx/dlarz/dlatzm: slice dot plus axpy; Right case as column axpys
- [x] dtrsm/dtrsv/dtrtrs/dpotrs: column-oriented solves
- [x] dgetrf/dgetrs/dgetri/dpotrf/dtrtri: slice trailing updates
- [x] drot, dlasr, la/aux.rs lacpy/laset/lascl: hoisted slice loops
- [x] Chapter M own-loop routines
- [x] Chapters S/N own-loop routines
- [x] Chapters A/D/T own-loop routines
- [x] Compare against baseline (5 seeds: baseline failed mb04ty, mb04vd, mb04vx, sb08cd; merged code fails none)
- [ ] Regenerate benchmarks for touched routines
