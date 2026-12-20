# Fix the slowdowns introduced by the SIMD pass

Prompt: "Fix the slowdowns"
Source: docs/simd-evaluation.md, section "Slowdowns introduced by the pass".
Targets (old/new Rust A/B): mb02dd, mb02fd, mb01vd, mb04tu, ib01my, mb02cd, tg01jd, sb01md, mb02cx, sb04my, mb02gd, mb01yd, mb01ry.

## Questions and the answers this plan assumes

1. Bit-exact with the current code? Contiguous paths: yes. Strided paths go back to the pre-pass sequential order, which is allowed outside `bitwise: true` cases.
2. Fix inside `src/la/simd.rs` or at each call site? Both: new view-based kernels in simd.rs, then the hot callers switch to them.
3. Remove the copying helpers? No. They stay for callers whose views are always contiguous.
4. Small-length threshold for `dot`? Sequential loop below `LANES`; this is what it already computes there.
5. Scratch buffers? A stack buffer for lengths up to 16, heap above, instead of `vec!` per call.
6. `unsafe`, intrinsics, FMA, target-cpu? None, same as the vectorization plan.
7. Rework blocked Householder or sb03my in this plan? No; slowdowns only.
8. Pre-existing compare failures? Out of scope; the 5-seed compare must still pass.
9. Verification of speed? Old (8f2f6f5) vs new A/B on the 13 routines, same machine, back to back.
10. Routines still slower after the fix? Reported with cause, not hidden.
11. The uncommitted rlicot-ref/build.rs change? Untouched; not ours.

## TODO

- [x] Save this plan to plans/
- [x] simd.rs: view-based dot/axpy/scal/rot with in-place strided paths and a small scratch buffer
- [x] la kernels: drot, dlarf, dlarfx, dlatzm, dlarz, dger, dsyr2, level1, level2 use the view kernels
- [ ] dpotrf Upper: in-place strided path
- [ ] Routines: mb04tu, mb04yd, mb01vd, sb04my use the view kernels
- [ ] lib tests and 5-seed Fortran compare pass
- [ ] A/B on the 13 routines; update docs/simd-evaluation.md
