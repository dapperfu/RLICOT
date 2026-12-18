# Column-order DTRMV and DGEMV

The Rust `dtrmv` (no-transpose branches) and `dgemv` (transpose) in
`src/la/level2.rs` walk rows of column-major faer storage, striding a whole
column per step. Against the Fortran reference, MB01TD (the only `dtrmv`
caller) is 2.4-4.3x slower from n = 256. A scratch experiment showed a
column-order `dtrmv` on contiguous slices is 10.8x faster at n = 1024,
bitwise identical, putting MB01TD at ~117 ms vs Fortran's ~163 ms.

## Questions (answered with defaults; user approved the fix as proposed)

1. Follow reference BLAS loop order exactly (bitwise-comparable with Fortran)? [Yes]
2. Keep the public signatures of `dtrmv`/`dgemv`? [Yes]
3. Contiguous-slice fast path when the column is unit-stride, indexed fallback otherwise? [Yes]
4. Use faer's own kernels (`triangular::matmul`) instead? [No: changes rounding order vs reference]
5. Skip zero `x[j]` like reference BLAS (`IF (X(J).NE.ZERO)`)? [Yes, matches NaN propagation of Fortran]
6. Rewrite the transpose branches of `dtrmv` too? [No: already column-order dot products]
7. Fix `dgemv` transpose although nothing calls it yet? [Yes, before later ports depend on it]
8. Add unit tests for every uplo/trans/diag combination against a dense product? [Yes]
9. Change level-3 helpers? [No: they use faer matmul]
10. Accept the change only if the Fortran comparison still passes unchanged? [Yes]
11. Record benchmark numbers in this plan? [Yes]

## TODO

- [x] Save this plan to `plans/`
- [x] Rewrite `dtrmv` no-transpose branches column-wise, with tests for all modes (rewrite landed in 69949bb, committed by a concurrent session; tests in the following commit)
- [x] Rewrite `dgemv` transpose case as column dot products
- [x] Run unit tests and `cargo test -p rlicot-ref` (37 unit tests and the full Fortran comparison pass, in a worktree at c6799d2 because main does not build during the concurrent refactor)
- [x] Benchmark MB01TD against Fortran and record results

## Results (criterion `--quick`, MB01TD, Rust vs Fortran)

| n | Rust before | Rust after | Fortran |
|---|---|---|---|
| 8 | 362 ns | 645 ns | 537 ns |
| 64 | 33 us | 26 us | 41 us |
| 256 | 6.7 ms | 1.5 ms | 3.7 ms |
| 1024 | 696 ms | 92 ms | 150 ms |

Small sizes regressed (fixed per-call overhead of the slice helpers); from
n = 64 Rust is now faster than the Fortran reference.
