# SIMD throughput evaluation (second pass)

This page re-evaluates every source file after the vectorization pass in `plans/20261219_184953_simd-vectorization.md`. The first evaluation, written before that pass, is in git history at commit 8f2f6f5.

Reviewers read the current code. The speedups below come from one benchmark run on 2026-12-20: the Rust code before the pass (commit 8f2f6f5) and the Rust code after it (commit ae9e0e3) ran back to back, routine by routine, on the same machine.
- Settings: criterion, 1 s warm-up, 2 s measurement, 20 samples. Other work kept the machine at a load average of about 5.
- Treat a change under about 10% as noise.

`docs/benchmark.html` is not regenerated in this commit. Between its earlier run and today, the system default BLAS/LAPACK switched to OpenBLAS. The unchanged Fortran code then ran anywhere from 0.14x to 3.2x its old speed, so a new Rust/Fortran report would not be comparable with the old one.

## Measured effect of the pass

61 routines were timed: every routine the pass rewrote directly, plus those that moved most in the full run. The geometric-mean Rust speedup is **1.28x**.
- Faster by more than 10%: 32 routines.
- Slower by more than 10%: 13 routines.

tf01od and tf01pd are left out of these numbers. They got 18–21x faster from separate commits (3f2b123, 90a0026), not from SIMD.

| Routine | n | Before (ns) | After (ns) | Speedup |
|---|---|---|---|---|
| tf01pd | 1024 | 1,989,629 | 94,721 | 21.00x (separate commit, not SIMD) |
| tf01od | 1024 | 1,856,298 | 102,552 | 18.10x (separate commit, not SIMD) |
| tg01dd | 256 | 153,294,526 | 17,838,021 | 8.59x |
| mc03md | 1024 | 2,477,776,023 | 322,171,004 | 7.69x |
| mb03vd | 256 | 105,067,886 | 15,264,276 | 6.88x |
| tb01md | 128 | 9,017,277 | 2,104,141 | 4.29x |
| mb02vd | 256 | 46,952,738 | 12,241,388 | 3.84x |
| tg01cd | 256 | 120,259,739 | 42,766,846 | 2.81x |
| ma02hd | 1024 | 2,097,080 | 823,684 | 2.55x |
| ma02gd | 1024 | 1,258,054 | 524,945 | 2.40x |
| sb06nd | 128 | 23,148,970 | 9,757,262 | 2.37x |
| mb05od | 128 | 19,465,240 | 9,052,264 | 2.15x |
| mb01sd | 1024 | 2,255,892 | 1,072,209 | 2.10x |
| mb02od | 1024 | 10,963,510 | 5,240,480 | 2.09x |
| mb04ny | 1024 | 10,107 | 4,963 | 2.04x |
| mb04ld | 256 | 19,325,288 | 11,069,060 | 1.75x |
| mb03od | 256 | 15,708,300 | 9,001,187 | 1.75x |
| mb04yd | 1024 | 4,211,500,236 | 2,435,761,482 | 1.73x |
| nf01ay | 1024 | 20,967 | 12,499 | 1.68x |
| mb04oy | 1024 | 1,077,871 | 661,119 | 1.63x |
| sb02oy | 128 | 21,541,595 | 13,537,457 | 1.59x |
| mb03qd | 256 | 37,142 | 23,666 | 1.57x |
| sb02nd | 128 | 1,096,032 | 720,567 | 1.52x |
| nf01bd | 1024 | 157 | 107 | 1.47x |
| mb04kd | 256 | 13,908,805 | 9,914,918 | 1.40x |
| mb04py | 1024 | 100 | 76 | 1.31x |
| mb03md | 1024 | 582,732 | 451,958 | 1.29x |
| sb03qy | 256 | 164,847,891 | 129,374,384 | 1.27x |
| nf01by | 1024 | 16,940 | 13,425 | 1.26x |
| sb04px | 1 | 84 | 68 | 1.24x |
| mc01rd | 1024 | 5,606 | 4,893 | 1.15x |
| dg01od | 1024 | 32,044 | 28,048 | 1.14x |
| fb01vd | 128 | 756,728 | 665,727 | 1.14x |
| tb01id | 256 | 3,179,881 | 2,800,186 | 1.14x |
| sb04qy | 256 | 542,835 | 496,589 | 1.09x |
| mb04md | 1024 | 261,847,157 | 245,340,411 | 1.07x |
| mb03my | 1024 | 3,404 | 3,279 | 1.04x |
| mb02uv | 256 | 27,490,426 | 26,908,131 | 1.02x |
| mb02ny | 1024 | 15,606 | 15,290 | 1.02x |
| ab07md | 1024 | 37,345,394 | 36,771,627 | 1.02x |
| mb03ny | 128 | 5,767,600 | 5,786,358 | 1.00x |
| sb04mu | 512 | 3,149,802 | 3,170,125 | 0.99x |
| nf01bf | 64 | 12,684 | 12,846 | 0.99x |
| ab13md | 16 | 51,677,646 | 52,385,665 | 0.99x |
| sb04qu | 256 | 1,559,023 | 1,587,849 | 0.98x |
| tb01ty | 1024 | 798,213 | 814,183 | 0.98x |
| mb01td | 1024 | 110,362,345 | 112,786,914 | 0.98x |
| mb02yd | 256 | 2,255,433 | 2,356,221 | 0.96x |
| sb03oy | 1 | 119 | 125 | 0.95x |
| sb02mt | 1024 | 671 | 732 | 0.92x |
| mb01ry | 1024 | 126,547,918 | 148,362,432 | 0.85x |
| mb01yd | 1024 | 85,692,270 | 106,533,697 | 0.80x |
| mb02gd | 128 | 26,997 | 34,027 | 0.79x |
| sb04my | 1024 | 5,185,541 | 6,648,008 | 0.78x |
| mb02cx | 128 | 1,016,405 | 1,598,058 | 0.64x |
| sb01md | 16 | 11,426 | 18,088 | 0.63x |
| tg01jd | 128 | 14,468,961 | 23,867,681 | 0.61x |
| mb02cd | 128 | 318,219 | 535,673 | 0.59x |
| ib01my | 64 | 45,326 | 90,372 | 0.50x |
| mb04tu | 1024 | 1,612 | 3,549 | 0.45x |
| mb01vd | 16 | 10,091 | 22,462 | 0.45x |
| mb02fd | 128 | 103,244 | 248,888 | 0.41x |
| mb02dd | 128 | 175,501 | 497,109 | 0.35x |

## Slowdowns introduced by the pass

These come from the code. Measured slowdowns: mb02dd 0.35x, mb02fd 0.41x, mb01vd 0.45x, mb04tu 0.45x, ib01my 0.50x, mb02cd 0.59x, tg01jd 0.61x, sb01md 0.63x, mb02cx 0.64x, sb04my 0.78x, mb02gd 0.79x, mb01yd 0.80x and mb01ry 0.85x.

1. **Strided views are copied to the heap.** In `src/la/simd.rs`, `col_slice`, `mat_col`, `with_col_mut` and `with_mat_col` copy any column that is not unit-stride into a fresh `Vec`, and copy it back afterwards. Before the pass, a caller that handed a kernel a matrix row or a transposed matrix used indexed access with no allocation. Now it pays an allocation plus two copies on every call, and these calls sit inside O(n²)–O(n³) loops. Callers affected:
   - The `mb02c*` and `mb02gd` Col/Row variants, which transpose before calling `dgeqrf`, `dlarf` and `drot`.
   - `rot_rows` in sb01md, sb04nx, sb04ny, sb04rx, sb04ry, tg01bd and tg01hx.
   - mb04ow and mb04ox.
   - `dpotrf` Upper, which calls `mat_col` twice per inner step.

   **Fix:** give strided input a separate path that runs in place with no buffer, as `drot_rows` already does. Alternatively, convert the operand to contiguous storage once per call instead of once per column.
2. **Small operands pay for 8-lane setup.** `simd::dot` and the `dlarfx` fast paths now run on vectors of 2–4 elements: mb04tu, mb01vd, the bulge chase in mb03wd, and the generators in ib01my. On that few elements the 8-lane setup costs more than it saves. `dlarfx` Right also allocates a `vec![0.0; m]` on every call.

   **Fix:** keep the plain loop below a length threshold, and add fixed-size paths for 2 and 3 elements.
3. **Kernels allocate on every call.** `dgemv` copies x into a `Vec`. `dlarf` and `dlatzm` Right allocate `w`. `dorm2r`, `dormqr` and `dgehrd` allocate `v` for each reflector.

### Status after the fix pass (plans/20261220_092515_simd-slowdown-fixes.md)

All 13 are fixed. `src/la/simd.rs` gained view kernels (`dot_col`, `axpy_col`, `axpy_to_col`, `axpy_from_col`, `dot_col_slice`, `scal_col`, `zip_col`) that use the slice kernels for unit-stride columns and run strided columns in place with no buffer, plus `with_scratch`, a work buffer kept on the stack up to 16 elements. `simd::dot` runs a plain loop below 8 elements. The kernels switched over are drot, ddot/daxpy/dscal, dger, dsyr2, dlarf, dlarfx, dlatzm, dlarz and dgemv. dtrmv, dtrsm and dpotrf Upper copy a strided operand once per call. dlacpy/dlaset/dlascl work in place. The routines switched over are mb04tu, mb04yd, mb01vd and sb04my. The cause of the mb02fd slowdown was dlacpy on a transposed R; the reviewers had blamed dtrsm and dlarf.

Old (8f2f6f5) vs new (60272fc) Rust, largest size, same machine, back to back. Run-to-run noise is about ±15%.

| Routine | Before fix | After fix |
|---|---|---|
| mb02dd | 0.35x | 1.11x |
| mb02fd | 0.41x | 0.94x |
| mb01vd | 0.45x | 1.47x |
| mb04tu | 0.45x | 0.97x |
| ib01my | 0.50x | 1.06x |
| mb02cd | 0.59x | 1.17x |
| tg01jd | 0.61x | 1.12x |
| sb01md | 0.63x | 1.01x |
| mb02cx | 0.64x | 1.03x |
| sb04my | 0.78x | 1.17x |
| mb02gd | 0.79x | 0.87x |
| mb01yd | 0.80x | 1.00x |
| mb01ry | 0.85x | 1.07x |

The earlier wins held: tg01dd 7.5x, mc03md 8.3x, mb03vd 6.0x. Library tests (746) and the 5-seed Fortran comparison pass on 60272fc.

## Remaining opportunities, ranked

1. **Fix the slowdowns above first.** Done; see the status table above.
2. **Blocked Householder.** `dgeqrf`, `dormqr`, `dorgqr`, `dgehrd`, `dgerqf` and `dlarf` are still unblocked level-2 sweeps. A compact-WY form that uses faer matmul would reach about 130 routines. It reorders sums.
3. **`sb03my` and `sb03mx`**, the Lyapunov solvers under every Riccati solve. They allocate a `Mat` and a `Vec` for each block pair and use serial strided dots. Through sb02rd and sb02qd, they set the run time of the sb02/sb03/sb10 routines that time out at 600 s.
4. **Sylvester and Lyapunov block kernels.** sb04py, sb03ot, sb03or, sg03ax, sg03ay, sg03bw and sb04rv use serial closure dots over strided rows and allocate tiny matrices per step. Reading rows through a transposed copy, using `simd::dot` and keeping 2x2 buffers on the stack would fix all of them.
5. **Level-3 helpers.** `dtrmm`, `dsyrk` and `dsyr2k` (src/la/level3.rs) compute the full product and then copy one triangle. Triangular matmul would halve the flops.
6. **Hand-written products that should be matmul:** mb05od (Padé powers), mc03md, mb03ry, tc04ad, tf01md, tf01mx, ib01qd, ib01rd, ab09ax, ab09ix and ab13md.
7. **Strided kernels still left:** `drot_rows`, the `dpotrf` Lower case, the `dtrsm` Right side, and the row swaps in `dgetrf`, `zgetrf` and `dgetrs`.
8. **Bit-exact changes in the cases marked bitwise:**
   - Tiled transposes in ab07md, ma02ad and ma02ed.
   - Column-outer scans in tg01ad and tb01ty.
   - Running row maxima in mb04ud and mb04tt.
9. **Not SIMD.** The gamma-scan trials in sb10ad are independent and could run on threads. nf01ay and nf01by are bound by scalar `exp`/`tanh`; a vector `exp` would change results at the ulp level.

## Verdict counts (current code)

- **YES**: a concrete improvement remains.
- **REGRESSION-RISK**: the code, as the pass left it, probably costs throughput.
- **VIA-LA**: the cost is in `src/la` kernels.
- **DONE**: already vectorized.
- **NO**: SIMD won't help here.

| Verdict | Rows |
|---|---|
| REGRESSION-RISK | 19 |
| YES | 107 |
| VIA-LA | 175 |
| DONE | 107 |
| NO | 147 |

## Per-routine results

### REGRESSION-RISK (19)

| File | Routine | Measured speedup | Reason |
|---|---|---|---|
| `src/m/mb02/mb02cd.rs` | mb02cd | 0.59x | TypeT::Col transposes T so every dgeqrf/dlarf column in mb02cx/mb02cy is strided: col_slice/with_col_mut allocate and copy per column per reflector. Row type unaffected. |
| `src/m/mb02/mb02cv.rs` | mb02cv | – | TypeG::Row transposes f1,f2,g so dlarf Right/drot/hyp_rot see strided columns: with_mat_col/with_col_mut buffer per column. hyp_rot on contiguous columns still uses indexed loop (YES, bit-exact slices). |
| `src/m/mb02/mb02gd.rs` | mb02gd | 0.79x | Row mode calls mb02cv(TypeG::Row) which transposes all views so dlarf/drot buffer strided columns per call; rb copy loops are element-indexed (use slice copy). |
| `src/m/mb03/mb03wd.rs` | mb03wd | – | Bulge chase calls dlarfx on 2-3 wide/high blocks: Right allocates vec w per call; Left runs 8-lane simd::dot on 2-element columns per column (overhead exceeds scalar). drot_rows strided. |
| `src/m/mb04/mb04ow.rs` | mb04ow | – | drot on strided matrix row (row_mut().transpose_mut()) with contiguous x: with_col_mut allocates and copies the row in and out every i (2 Vec per i). |
| `src/m/mb04/mb04ox.rs` | mb04ox | – | drot on strided row of A each i: with_col_mut Vec alloc + copy-in/out (n allocations per call); add a row-strided rotation kernel with no buffer. |
| `src/s/sb01/sb01md.rs` | sb01md | 0.63x | rot_rows passes strided row views to drot, which now copies each into a freshly allocated Vec and back per rotation (line 12-19); row dot (line 82) is strided serial. Use direct in-place strided rotate. |
| `src/s/sb04/sb04nx.rs` | sb04nx | – | rot_rows (sb04ny.rs:15) feeds strided row views to drot -> with_col_mut allocates and copies two Vecs per Givens rotation (m2^2 rotations). Also dense w Mat plus dtrcon per call. |
| `src/s/sb04/sb04ny.rs` | sb04ny | – | rot_rows/rot_cols helper: row rotations hit drot's strided buffer path (2 Vec allocs + copy-back per rotation). Rotate in place with drot_rows or keep w transposed so rows are columns. |
| `src/s/sb04/sb04rx.rs` | sb04rx | – | step() row rotations via drot on strided two_rows_mut views (line ~85): each rotation allocates two Vecs and copies back; dense w plus dtrcon. Rotate rows in place. |
| `src/s/sb04/sb04ry.rs` | sb04ry | – | Same rot_rows pattern as sb04ny (strided drot buffering per rotation) for the Row case; Column case contiguous. |
| `src/t/tf01/tf01my.rs` | TF01MY | – | Per step dgemv: x collected into Vec (3 allocs/step) and y row_mut is strided so with_slice buffers and writes back (:55). Write outputs to a contiguous state matrix then gemm. |
| `src/t/tg01/tg01bd.rs` | TG01BD | – | rot_rows (:24) passes strided row views to drot, which with_col_mut copies into two Vecs and writes back per Givens rotation (4 per step). Use drot_rows or a reused buffer. |
| `src/t/tg01/tg01hx.rs` | TG01HX | – | rot_rows (:39) strided row drot now buffers two Vecs per rotation (3 row rotations per step). Also Mat::from_fn copy per block (:299). dlarf calls on narrow band blocks (k=lbe+1) too short to vectorize. |
| `src/la/dgelsy.rs` | dgelsy | – | l.89 copies whole A (to_owned) every pivot step, O(mn^2) total; apply_reflector (l.16-25) indexed serial dot/axpy; use column slices + dlarf. Bit-exact if serial order kept. |
| `src/la/simd.rs` | col_slice | – | Strided input allocates a Vec copy every call; callers in per-column/per-row loops (mat_col on transposed views) pay O(n) alloc each iteration. |
| `src/la/simd.rs` | mat_col | – | Same as col_slice: on row-major/transposed MatRef every column access heap-copies; used inside O(n^2) loops in trsv_slice, dgetrs, dgecon, dpotrf. |
| `src/la/simd.rs` | with_col_mut | – | Strided column gathered to Vec, run, scattered back per call; used per column in dlarf/dger/dsyr2/dtrsm, so transposed operands pay alloc+copy per column. |
| `src/la/simd.rs` | with_mat_col | – | Thin wrapper over with_col_mut; same per-call buffer on strided matrices. |

### YES (107)

| File | Routine | Measured speedup | Reason |
|---|---|---|---|
| `src/a/ab07/ab07md.rs` | ab07md | 1.02x | Bitwise: swap loop a[(i,j)]<->a[(j,i)] (ab07md.rs:44) walks a stride-n row against a column, cache-hostile at n=1024 (ratio 3.18). Use 8x8/32x32 tiled in-place swap and tiled transposes instead of to_owned; bit-exact. |
| `src/a/ab09/ab09ax.rs` | ab09ax | – | Per-column dtrmv loop (ab09ax.rs:63) is one triangular product, and ab09ax_project does per-column dgemv (ab09ax.rs:95), each copying x into a Vec (level2.rs:37). Replace with one dtrmm/dgemm on masked Schur factor; reorders sums. |
| `src/a/ab09/ab09ix.rs` | ab09ix | – | Same as ab09ax: per-column dtrmv (ab09ix.rs:103) and per-column dgemv (ab09ix.rs:201) each allocate and run O(k) level-2; make single dtrmm/dgemm calls. Reorders sums. |
| `src/a/ab13/ab13md.rs` | ab13md | 0.99x | g20 = Finv*G_k (ab13md.rs:555-562) is a complex gemm done by caxpy c64 loops; H assembly (ab13md.rs:567-573) is a serial complex dot per (k,j), mt^2*nn work. Use faer complex matmul and a real [re;im] gemm for H; also zpz (ab13md.rs:320) and gr dot with p%n,p/n indexing. Reorders. |
| `src/a/ag08/ag08by.rs` | ag08by | – | drot_rows (la/drot.rs:25-30) is strided row access, used at ag08by.rs:178-179; dnrm2 on strided rows (ag08by.rs:143,215) is serial scaled. Make drot_rows column-tiled or store transposed; two-pass vector dnrm2 reorders. |
| `src/d/dg01/dg01md.rs` | dg01md | – | Low: stages i=1,2 have inner trip counts 1-2 per chunk (dg01md.rs:59-70) so SIMD does not engage; special-case stage 1 (twiddle 1,0) and fuse stages 1-2 as radix-4 (bit-exact for finite data). Bit-reverse is scalar O(n). |
| `src/d/dg01/dg01od.rs` | dg01od | 1.14x | Butterfly (dg01od.rs:187-205) reads r/s via reversed r[cnt-1-k] with bounds checks and deinterleaves weights via chunks_exact(2); small len stages dominate block overhead. Use rev iterators, split cos/sin arrays, fuse first two stages; bit-exact. |
| `src/f/fb01/fb01td.rs` | fb01td | – | Per-column dtrmv loop (fb01td.rs:60) is one triangular product: replace with a single dtrmm/triangular matmul; ddot/daxpy loop (fb01td.rs:81) is O(n^2) short. Bounded gain; reorders. |
| `src/f/fb01/fb01vd.rs` | fb01vd | 1.14x | Ratio 0.59 but allocation heavy: sym_upper from_fn with branch and strided read per element (fb01vd.rs:12), 8 temporary Mats, A*Pm*A^T + B*Q*B^T builds full n x n products when only the upper triangle is kept (fb01vd.rs:106), triangle() copy, dpocon forms explicit inverse (dtrcon.rs:71-77). Fuse into symmetric updates, mirror by columns. |
| `src/i/ib01/ib01md.rs` | ib01md | – | col_axpy (ib01md.rs:50-55) indexes one Mat for src and dst so aliasing blocks vectorization; split two columns (bit-exact). Cholesky path: m x m rank-1 updates with Option-match closures pu/py in inner loops (ib01md.rs:185-205) and syrk_tn full product then triangle copy (ib01md.rs:39-47). |
| `src/i/ib01/ib01my.rs` | ib01my | 0.50x | hyp_step rotation (ib01my.rs:67-72) and dlarf Left on (m+l+1)-row generators walk rows of column-major gp/gn with stride; store generators row-major or lane across columns so tiny-nrg dots vectorize. copy_block/save_upper (ib01my.rs:75-89) are aliased indexed copies; use copy_within/split columns. |
| `src/i/ib01/ib01qd.rs` | ib01qd | – | Simulation x_{t+1}=Ah x_t per (input,state) pair (ib01qd.rs:89-114) allocs xn every step and does row-strided dots; batch all columns as a recurrence with faer matmul. Doubling loop (ib01qd.rs:131-139) is a hand-written product with column-strided inner k; use matmul on Hessenberg-masked Ah. Reorders. |
| `src/i/ib01/ib01rd.rs` | ib01rd | – | mul_hess (ib01rd.rs:37-47) is a hand-written G*Hess(P) product with inner k stride lddw; replace with faer matmul. Output simulation (ib01rd.rs:109-131) allocs xn per step and uses row-strided c[(j,i)], ah[(i,q)] dots; use column form. |
| `src/m/ma02.rs` | ma02ad | – | Transpose copy element-indexed, strided read; cache-blocked tile transpose for large matrices (bit-exact, memory-bound). |
| `src/m/ma02.rs` | ma02bd | – | Bitwise: Left reversal per column swaps via indexed loop; use slice reverse per column (vectorizes), Right is column swap (swap_cols). Reorder-free. |
| `src/m/ma02.rs` | ma02dd_pack | – | Bitwise: per-element ij copy of contiguous column segment; use copy_from_slice per column. |
| `src/m/ma02.rs` | ma02dd_unpack | – | Bitwise: per-element ij copy; use copy_from_slice per column. |
| `src/m/ma02.rs` | ma02ed | – | Bitwise: match uplo inside inner loop and strided transposed copy; hoist branch and tile the transpose. |
| `src/m/mb01/mb01qd.rs` | mb01qd | – | Scaling loop a[(i,j)]*=mul over rows_of range per column uses faer indexing; use column slice simd::scal over range; bit-exact. Rare overflow path, low gain. |
| `src/m/mb01/mb01vd.rs` | mb01vd | 0.45x | Kronecker inner loop re-tests alpha==0 and beta==0 per element inside closure per (ia); hoist into specialised loops. Also with_mat_col per ia would copy whole strided column if C is row-major (quadratic). |
| `src/m/mb02/mb02cu.rs` | mb02cu | – | rot_below/hyp_below (contiguous columns, faer indexing) can use col slices elementwise, bit-exact; nrm2 hypot fold and swap_rows are strided/serial. Typeg::Row transposes making all of it strided. |
| `src/m/mb02/mb02cx.rs` | mb02cx | 0.64x | hyp_rot (also used by mb02cv, mb02cy) is x[t]/c - s/c*y[t] via ColMut indexing; on contiguous columns use slices so it vectorizes (div), bit-exact. Row type is strided by nature. Col::from_fn per reflector. |
| `src/m/mb02/mb02hd.rs` | mb02hd | – | rb[(r,posr)]=p1[...] copy loops per step use faer indexing; replace with column slice copy_from_slice (bit-exact). Generator update via mb02cu/mb02cv Column mode (contiguous). |
| `src/m/mb02/mb02jx.rs` | mb02jx | – | Raw-pointer get/set loops for contiguous copies and r*temp - a*g update (no-alias unprovable) block vectorization; use slices (copy_within/axpy-like), bit-exact. Column swaps strided. dnrm2 serial via la. |
| `src/m/mb02/mb02kd.rs` | mb02kd | – | Loops over m*n small faer matmuls of k x l blocks; assemble block Toeplitz once (block_toeplitz) and do one matmul to cut call overhead for small k,l; reorders sums. |
| `src/m/mb02/mb02nd.rs` | mb02nd | – | Householder application loop: per row i1 serial inprod over gathered columns c[(i1,iwork[j])]; rewrite column-wise (axpy over i1 per iwork column), same per-element order so bit-exact, vectorizes. |
| `src/m/mb02/mb02rz.rs` | mb02rz | – | Complex back/forward substitution runs row-oriented serial dots over strided h[(i,j)]; column-oriented axpy form would be contiguous (non-bitwise). Complex math limits gain. |
| `src/m/mb02/mb02td.rs` | mb02td | – | Condition estimator solves use row-oriented serial s -= h[(i,j)]*x[j] with strided h; column-oriented axpy (contiguous) is faster, reorders sums. O(n^2) per dlacn2 iteration. |
| `src/m/mb02/mb02tz.rs` | mb02tz | – | Same strided row-oriented complex triangular solves as mb02td; column-oriented axpy possible (non-bitwise); complex limits gain. |
| `src/m/mb02/mb02uv.rs` | mb02uv | 1.02x | Complete-pivot search double loop over a[(ip,jp)] is O(n^2) per step (same order as rank-1 update); vectorize abs-max with lane maxima then locate first index, bit-exact. Row swap strided; lcol collect per step. |
| `src/m/mb02/mb02wd.rs` | mb02wd | – | CG: dot/nrm2 closures are serial iter().sum() (no vectorization); use simd::dot. Vector update loops are plain slices. dsymv dominates per iteration so gain small. |
| `src/m/mb02/mb02yd.rs` | mb02yd | 0.96x | Back substitution t += r[(i,j)]*c[i] serial over contiguous column: use simd::dot (reorders). Main O(n^3) rotation loop already uses with_mat_col slice loop (DONE). |
| `src/m/mb03/mb03qy.rs` | mb03qy | – | Rotations on columns l,l1 (contiguous, 2 loops over i) use faer indexing; use drot_cols/slices, bit-exact. Row rotation strided. O(n) per call, low gain. |
| `src/m/mb03/mb03rd.rs` | mb03rd | – | X column scaling x[(i,j)]*=sc and dnrm2 per column use indexed loops; use scal on column slice (bit-exact) and faer norm for dnrm2. O(n^2) vs X*A12 matmul (DONE). |
| `src/m/mb03/mb03ry.rs` | mb03ry | – | Inner s += a[(i,p)]*c[(p,j)] is a serial dot over strided A row for the Sylvester back substitution; replace by matmul of A(k..kk,kk..m)*C(kk..m,..) like the l>0 update; reorders. |
| `src/m/mb04/mb04md.rs` | mb04md | 1.07x | Balancing: per column abs-sum c and strided row abs-sum r with j!=i branch inside loop; split into slice sums (simd) and scale loops a[(i,j)]*=g strided. Non-bitwise OK; O(n^2) per sweep. |
| `src/m/mb04/mb04tt.rs` | mb04tt | – | Pivot search bmx fold(f64::max) over column per l is O(m*nj) per step (same order as rotations): lane-max vectorize, bit-exact. Column swap uses indexing; rotations drot_rows are strided. |
| `src/m/mb04/mb04tx.rs` | mb04tx | – | tu_cols rotates two contiguous columns through faer indexing; use slices (bit-exact) like drot_cols. tu_rows strided by nature. |
| `src/m/mb04/mb04ud.rs` | mb04ud | – | Pivot search emx = row abs-max over strided e[(row,j)] for every l (O(m*k) per step, same order as dlarf update): do column-wise running max into rowmax vector (contiguous, bit-exact). Row swap strided. |
| `src/m/mb04/mb04vx.rs` | mb04vx | – | tu_cols rotates two contiguous columns through faer indexing; use slices (bit-exact). tu_rows strided by nature. |
| `src/m/mb04/mb04xy.rs` | mb04xy | – | For each selected column i and each reflector l a Col w is rebuilt from strided row x[(l,c+k)] and dlarf Left applied to one column; hoist w per l and apply to all selected columns (bit-exact). |
| `src/m/mb05/mb05md.rs` | mb05md | – | a[(i,j)]*=d[i] loops i outer, j inner: row-strided, interchange to column loop (bit-exact). dtrmm/dtrsm/dgemm/dtrcon dominate otherwise. |
| `src/m/mb05/mb05od.rs` | mb05od | 2.15x | Padé power vectors: n columns x (ndiag-1) matvec (axpy-based, memory-bound, O(ndiag n^3)) into strided pw[(i,k)]; replace by repeated matmul A^k = A*A^(k-1) with accumulations; reorders. |
| `src/m/mb05/mb05oy.rs` | mb05oy | – | Back-scaling a[(i,j)]*=scale[i] loops row-outer/column-inner (strided); interchange to contiguous columns, bit-exact. Permutation swaps strided O(n). |
| `src/m/mc03/mc03md.rs` | mc03md | 7.69x | Matrix polynomial product hand-written as per-column axpy loops with tmp; replace per (k,i) pair by faer matmul accumulate into p3[k+i] (reorders). Final zero test also scalar-indexed. |
| `src/m/md03/md03bx.rs` | md03bx | – | gnorm sum += col[k]*e[k] serial over contiguous column; simd::dot (reorders); O(n^2). Cost mostly dgeqp3/dormqr (la). |
| `src/m/md03/md03by.rs` | md03by | – | rx[i] -= t*r[(i,j)] and rx[i] += -xl*r[(i,j)] column loops use faer indexing: use column slice axpy (bit-exact); ddot call allocates Col::from_fn(j+1,qtb) per j (use slice). |
| `src/n/nf01/nf01ay.rs` | nf01ay | 1.68x | Per-element exp (branchy tanh, nsmp*nn*l calls) dominates; branch-free polynomial exp slice kernel autovectorizes (ulp-level change). Also the nz axpys per neuron could be one gemm Z*W. |
| `src/n/nf01/nf01bd.rs` | nf01bd | 1.47x | lths full simulations (nf01ad: tf01mx+nf01ay exp) for forward differences; batch/parallelise perturbation columns, SIMD exp; own FD/dot loops already vectorized by the pass. |
| `src/n/nf01/nf01bu.rs` | nf01bu | – | Expands compressed J to dense m x n (per-element i/bsm, c/bsn divisions) then dsyrk/packed dots: wastes bn-fold flops. Compute block-diagonal J_k'J_k and border blocks directly with gemm; exact zeros so only add order differs. |
| `src/n/nf01/nf01bv.rs` | nf01bv | – | Packed branch: n^2/2 serial closure dots j[(r,a)]*j[(r,b)] over m rows plus Box<dyn Iterator> per column; use simd::dot on mat_col or one dsyrk then pack (reorders sums). Full branch DONE. |
| `src/n/nf01/nf01by.rs` | nf01by | 1.26x | Pass made columns contiguous, but tanh exp per element (nsmp*nn) is scalar libm and two Vec allocs per neuron (t, jib); SIMD exp kernel plus hoisted buffers. J^T e is dgemv. |
| `src/s/sb02/sb02mt.rs` | sb02mt | 0.92x | Upper G/Q update: m axpys of length j per column (O(n^2 m)); equals triangle of B*W, so dgemm/dsyr2k is faster. Lower path allocates bj Vec per column. dpotrf/dtrsm Right/dsytrs dominate otherwise. |
| `src/s/sb02/sb02oy.rs` | sb02oy | 1.59x | Q'Q and R'R built from per-element dot of mat_col pairs (lines 149, 200) = dsyrk; use faer syrk. Fill loops branch on lfacq/sym per element; mat_col copies if q is a transposed view. |
| `src/s/sb03/sb03mx.rs` | sb03mx | – | Discrete Lyapunov back-substitution: serial closure fold sums with branchy sym() DSYMV (O(n^3)) over strided rows (cc!(k1,j)); use mirrored symmetric columns plus simd::dot/gemv and hoist branch (reorders sums). |
| `src/s/sb03/sb03my.rs` | sb03my | – | Hot kernel of sb03md/qd/rd/sb02rd: per block pair allocates Mat (vec) and Vec ks, serial indexed dots, row-strided c[(k,p)] and a[(k,p)] (trans case). Use mirrored columns, a transposed copy, simd::dot, stack 2x2. |
| `src/s/sb03/sb03or.rs` | sb03or | – | Per diagonal block allocates 5+ tiny Mats (g, v, vt, x, at) and serial strided dots over s rows (ltrans); called O(n) times from sb03ot. Stack arrays plus simd::dot. |
| `src/s/sb03/sb03ot.rs` | sb03ot | – | Per step allocs w(ks x4), x, zero Mats; ~12 passes over w and strided row reads ss!(k,k+j), rr!(k,..); then mb04od/sb03or O(ks^2). Fuse passes, reuse buffers, read rows via transposed copy. |
| `src/s/sb04/sb04mr.rs` | sb04mr | – | Packed Hessenberg elimination: row update dd!(iprm1+k) += mult*dd!(..) is axpy on one slice with aliasing bounds checks; split_at_mut plus simd::axpy bit-exact. Back-substitution dot is indirect (ipr), serial. |
| `src/s/sb04/sb04mw.rs` | sb04mw | – | Same packed elimination as sb04mr: row axpy (line ~71) with bounds checks and aliasing; split_at_mut plus simd::axpy bit-exact. |
| `src/s/sb04/sb04py.rs` | sb04py | – | Discrete Sylvester block back-substitution: ~60 closure dots (lines 155-500), serial, with row-strided aa(k,..) and cc!(k,..) reads, plus 2 Mat allocs per 2x2 block. Transposed copies of A and C plus simd::dot. |
| `src/s/sb04/sb04qr.rs` | sb04qr | – | Packed order-2m elimination: row updates d[iprm1+k] += f*v is axpy over contiguous range (line ~85, buffers v copied elementwise); split_at_mut plus simd::axpy bit-exact. |
| `src/s/sb04/sb04rv.rs` | sb04rv | – | rhs_vectors: O(len^2) matvecs written as scalar closures with abschr branch inside inner loops and row-strided ba[(p,r)]/c[(k,p)]; replace by faer matvec/dgemv (sb04nv already does) per column pair. Reorders. |
| `src/s/sb04/sb04rw.rs` | sb04rw | – | Same rhs_vectors helper as sb04rv (width 1): branch in inner loop, strided reads, per-call Vec; use dgemv. |
| `src/s/sb09/sb09md.rs` | sb09md | – | Per (i,j) loops k over h1[(i,k*nb+j)], i.e. stride nc*nb between loads. Interchange: outer j,k, inner i over contiguous column with per-i accumulators and noflow mask; bit-exact (order of k preserved). |
| `src/s/sb10/sb10jd.rs` | sb10jd | – | Scaling loop (lines 94-106) multiplies a[(j,i)] along a row (strided) interleaved with column work; O(n^2) so low gain. Rest is gemm/dgesvd. |
| `src/s/sg03/sg03ax.rs` | sg03ax | – | Generalized Lyapunov block back-substitution: 16 closure .sum() dots over strided x rows, per-block Vec/Mat allocs in solve() (mb02uv/uu). Mirror x, simd::dot, stack arrays. |
| `src/s/sg03/sg03ay.rs` | sg03ay | – | Same pattern as sg03ax (transposed/discrete): serial closure dots over row-strided x (lines 120-200), heap Vec m/rhs/Mat per block solve. |
| `src/s/sg03/sg03bw.rs` | sg03bw | – | Generalized Sylvester block solve: 4 serial closure dots per block over strided x row (x[(ma+i,p)]) and Mat/Vec allocs per block; mirror/transposed copy plus simd::dot, stack arrays. |
| `src/t/tb01/tb01id.rs` | TB01ID | 1.14x | Column sums vectorized, but row scans (ro at :132, asum_row, amax of B rows, row scaling of A and B) stay stride-n. Maintain per-row sums via column updates; reorders FP. |
| `src/t/tb01/tb01td.rs` | TB01TD | – | B row swaps/row scaling (b[(k,j)]*=1/s, :89) iterate rows over columns, stride n. Interchange to column-outer with per-row factor; bit-exact. Small O(nm). |
| `src/t/tb01/tb01ty.rs` | TB01TY | 0.98x | Bitwise. Rows mode (:63) sums and scales strided rows. Sweep columns accumulating s[i] in same j order, then scale by column: exact and vectorizes across i. Columns mode: interleave 4 columns. |
| `src/t/tb01/tb01vy.rs` | TB01VY | – | Per-column dot over l (:85) and axpy loops could use simd::dot/axpy on w column slices; reorders. Gain only for l>=8; otherwise NO. |
| `src/t/tb01/tb01xd.rs` | TB01XD | – | Bitwise. Anti-transpose swap scans all n^2 (i,j) with band and ordering branch (:68), both operands strided. Loop only band/half, j outer, block for cache; bit-exact. |
| `src/t/tb01/tb01yd.rs` | TB01YD | – | Bitwise. Mat::from_fn gather (:24) allocs n^2 and reads reversed; do in-place column reversal and column-pair swap by slices. B row swap loop is row-outer strided; make column-outer. |
| `src/t/tb04/tb04ay.rs` | TB04AY | – | ucoeff accumulation (:151) sums over q with cz[(j,q)] stride mwork, j innermost-outer. Interchange (q outer, j inner vector, per-j sum order kept): bit-exact. Per-i to_owned copies and tb01zd are VIA-LA. |
| `src/t/tb05/tb05ad.rs` | TB05AD | – | G = C*x hand loop (:187) with strided C row and complex serial sum; use faer c64 matmul or column axpy. B/C scaling loops at balance stage are row-strided (minor). LU in mb02sz is elsewhere. |
| `src/t/tc04/tc04ad.rs` | TC04AD | – | B -= C'*D triple loop (:128) is O(n*m*p) hand-written; replace with dgemm (Trans::Yes). Not bitwise case; sum order changes. Others are O(index) copies. |
| `src/t/tc05/tc05ad.rs` | TC05AD | – | Horner closure (:49) calls dyn Fn with a left/right branch per element per degree. Hoist branch, loop over j contiguous with split re/im arrays; bit-exact. zgetrf/zgetrs VIA-LA. |
| `src/t/tf01/tf01md.rs` | TF01MD | – | 3 tiny faer matmul dispatches per step. Keep only A*x+B*u in the loop, store states, compute Y = C*X + D*U with one gemm afterwards; reorders. State recurrence stays sequential. |
| `src/t/tf01/tf01mx.rs` | TF01MX | – | One (n+p)x(n+m) matvec per step plus copies. Split recurrence (A,B rows) from output (C,D rows) and batch outputs into one gemm; reorders. |
| `src/t/tf01/tf01nd.rs` | TF01ND | – | Hessenberg product (:64) walks rows of A at stride n over O(n^2) entries with a branch; column-axpy interchange with same j-order is bit-exact. Plus 2 Vec allocs per step in dgemv. |
| `src/t/tf01/tf01qd.rs` | TF01QD | – | Serial dot over l (:39) with stride nb*ldh into h. Gather the (i,j) series into a contiguous buffer and use simd::dot with reversed coefficients; reorders; gain scales with order r. |
| `src/t/tf01/tf01rd.rs` | TF01RD | – | ca = &ca * a (:37) allocates n*nc matrix every step; ping-pong two preallocated buffers with faer matmul. Minor. |
| `src/t/tg01/tg01ad.rs` | TG01AD | – | Bitwise. Iteration loops (:123-:167) rescan a,e rows (stride l) and b/c row maxima for threshold masks that never change. Hoist masks and counts out of the loop, column-outer accumulation per-row same order: exact. Also final scaling loops. |
| `src/t/tg01/tg01fd.rs` | TG01FD | – | permute_cols (:36) builds Mat::from_fn copy and element scatter per call; use column copy_from slices in a reused buffer; bit-exact. Rest is dormqr/dlatzm VIA-LA. |
| `src/la/dgeqp3.rs` | dgeqp3 | – | Reflector apply vectorized; column swap (l.~29) still indexed loop, use two_cols_mut swap_with_slice; bit-exact, O(mn) per pivot. |
| `src/la/dgerfs.rs` | dgerfs | – | Residual loop (l.51-58) indexes opa(i,k) closure with trans branch, row-strided for No; column-axpy residual over slices vectorizes (reorders unless serial kept). |
| `src/la/dgesv.rs` | dgesv | – | Rank-1 update vectorized; pivot-column divide and row swap (l.~35-45) still indexed/strided; swap could be folded per column. Bit-exact, O(n^2). |
| `src/la/dgetrf.rs` | dgetrf | – | Row swap over all n columns (l.30) strided and pivot-column scaling indexed; fold swap into column loop; blocked LU with dgemm is big win (reorders). |
| `src/la/dgetrs.rs` | dgetrs | – | Row swap closure (l.16) strided across columns; do x.swap inside with_mat_col as dgesv does; Trans::Yes serial sub-dots could use simd::dot (reorders). |
| `src/la/dlange.rs` | norm_of | – | Closure el() with branches per element and Frobenius fold(hypot) serial; used by dlantr and dlange Frobenius; scaled ssq per column would vectorize (reorders). |
| `src/la/dlansy.rs` | dlansy | – | Index-swapping closure, row-strided half, serial sums/powi; per-column slices for both halves would vectorize; Max bit-exact, sums reorder. One-off O(n^2). |
| `src/la/dpotrf.rs` | dpotrf | – | Lower path (l.23-41) still idx-closure, row-strided O(n^3); transpose-read as columns or column-axpy form; Upper sub_dot serial (simd::dot if non-bitwise). |
| `src/la/drot.rs` | drot_rows | – | Still indexed a[(i,j)] row-strided loop (l.25); for row-major callers could slice rows; else inherent stride. Bit-exact. |
| `src/la/dsytrs.rs` | dsytrs | – | ger/gemv closures (l.25-38) loop j outer over rhs with indexed a(i,c) closure; per-column slices + simd::axpy (bit-exact) for ger part; O(n^2*nrhs). |
| `src/la/dtrevc.rs` | dtrevc_right | – | Back-substitution uses axpy on columns, but w1 init (l.190) and cn (l.171) indexed; cn sums O(n^2) once, minor; main work vectorized. |
| `src/la/dtrsm.rs` | dtrsm | – | Side::Right gathers each strided row of b into x then trsv per row (l.48-58); column-oriented right solve (axpy over columns of b) is contiguous and bit-exact-orderable. |
| `src/la/dtrsv.rs` | dtrsv | – | trsv_slice transposed cases (l.50-75) keep serial sub-dot for bitwise order; non-bitwise callers could use simd::dot (reorders). No-trans uses axpy. |
| `src/la/level2.rs` | dgemv | – | beta scaling loop (l.30) still indexed y[i]; x always collected to Vec; Trans::No on strided a copies each column via column(); bit-exact fixes. |
| `src/la/level3.rs` | dgemm | – | beta scale() is indexed row-inner double loop (l.20); use per-column slices/faer scale. Matmul itself is faer SIMD. Bit-exact. |
| `src/la/level3.rs` | dtrmm | – | Materializes dense triangle (l.72) + temp r + copy back; faer triangular matmul halves flops and drops two n^2 allocs; reorders. |
| `src/la/level3.rs` | dsyrk | – | Full n x n product then copies triangle (l.108); faer triangular-output matmul halves flops; update_triangle is indexed with branch; reorders. |
| `src/la/level3.rs` | dsyr2k | – | Two full matmuls into temp (l.127-128) then indexed update_triangle; triangular-output matmul halves work; reorders. |
| `src/la/zgetrf.rs` | zgetrf | – | Row swap over n columns (l.29) strided, pivot scale indexed; c64 rank-1 interleaved mul vectorizes poorly, split re/im lanes would help; bit-exact if op order kept. |
| `src/la/zgetrs.rs` | zgetrs | – | Copies each b column into Vec, then indexed lu[(i,j)] inner loops (l.38-63); slice column views + zipped loops would autovectorize; bit-exact. |
| `src/la/zgetrs.rs` | zsolve | – | Same indexed complex substitution loops. |

### VIA-LA (175)

| File | Routine | Measured speedup | Reason |
|---|---|---|---|
| `src/a/ab01/ab01md.rs` | ab01md | – | dgehrd/dorgqr via dlarf; per reflector a Col alloc (dgehrd.rs:25) and dlarf Right allocs w. Unblocked Hessenberg reduction; blocked dlahr2 via faer matmul is the remaining lever. |
| `src/a/ab01/ab01nd.rs` | ab01nd | – | dormqr/dorgqr/mb03oy are unblocked dlarf sweeps with per-reflector Col::from_fn allocs (dormqr.rs:19); only compact-WY blocking with faer gemm gives more. Own loops are copies. |
| `src/a/ab01/ab01od.rs` | ab01od | – | dgerqf/dormrq via dlarf; per-reflector v copy (dormr2.rs:21, dormrq.rs:21). dgerq2 copies a strided row each step; blocked RQ via gemm is the lever. |
| `src/a/ab08/ab08nd.rs` | ab08nd | – | dlatzm Right (ab08nd.rs:189) allocs w per call (dlatzm.rs:30); reflectors via dlarfg. Own transposed reverse copy (ab08nd.rs:121) is strided O(n^2). |
| `src/a/ab08/ab08nx.rs` | ab08nx | – | mb03oy/mb03py + dorm2r + dlarf with per-reflector Col::zeros v (ab08nx.rs:158) and dlarf Right w alloc; dorm2r copies v each step. Tiny reflectors get little from 8-lane dot. |
| `src/a/ab09/ab09ad.rs` | ab09ad | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09bd.rs` | ab09bd | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09cd.rs` | ab09cd | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09ed.rs` | ab09ed | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09fd.rs` | ab09fd | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09gd.rs` | ab09gd | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09hd.rs` | ab09hd | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09hy.rs` | ab09hy | – | dgerqf/dormrq via dlarf (strided-row v copy) and dtrsm Left (trsv_slice transposed forms still use serial t-=a*x, dtrsv.rs:44-57); dgemm/dsyrk/dtrmm via faer. |
| `src/a/ab09/ab09id.rs` | ab09id | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09jd.rs` | ab09jd | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09jv.rs` | ab09jv | – | dtrsyl (dtrsyl.rs:59-61) and dtgsyl: scalar strided row-dot sums via closure .sum() and two Mat::from_fn allocs per block. Interchange to column axpy updates (reorders) is the remaining gain. |
| `src/a/ab09/ab09jw.rs` | ab09jw | – | Same dtrsyl/dtgsyl issue: strided row sums and per-block Mat allocs in dtrsyl.rs:55-97; own loops are O(n^2) transposes. |
| `src/a/ab09/ab09kd.rs` | ab09kd | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09kx.rs` | ab09kx | – | dtrsyl scalar strided sums with per-block allocs (dtrsyl.rs); own loops O(n^2) reversals. |
| `src/a/ab09/ab09md.rs` | ab09md | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab09/ab09nd.rs` | ab09nd | – | Driver delegating to ab09ax/ab09bx/ab09cx/ab09hy/ab09ix kernels; no own hot loop. See those rows (per-column dtrmv/dgemv, dtrsyl, dlarf). |
| `src/a/ab13/ab13cd.rs` | ab13cd | – | Cost is dgees Schur sweeps, dgesvd, dpotrf/dpotrs (rewritten) and small dgemm; own loops O(n^2) assembly (ab13cd.rs:152). |
| `src/a/ag08/ag08bd.rs` | ag08bd | – | dlarfg/dlatzm Right per column (ag08bd.rs:189,203), dlatzm allocs w and copies; own loops are O(n^2) copies. |
| `src/d/de01/de01pd.rs` | de01pd | – | Cost is two dg01od Hartley transforms; own O(n) mirrored loop (de01pd.rs:34) branches on lconv per element with reversed index. |
| `src/f/fb01/fb01qd.rs` | fb01qd | – | dtrmm (la/level3.rs:67-79: triangle copy, result Mat, full matmul at 2x flops) then mb04ld and dgelq2 reflectors via dlarf Right with row-strided v copy. |
| `src/f/fb01/fb01rd.rs` | fb01rd | – | dtrmm Right on masked Mat::from_fn copies (fb01rd.rs:41-42, branch per element), then mb04ld/mb04jd reflectors via dlarf. |
| `src/f/fb01/fb01sd.rs` | fb01sd | – | dgeqrf/dormqr per-reflector allocs dominate. Own qz/sx (fb01sd.rs:78-79) are row-strided serial dots O(n^2) that dtrmv would do; minor. |
| `src/i/ib01/ib01bd.rs` | ib01bd | – | Orchestrator; transposes via to_owned and ib01 kernels; cost in children and dgeqrf. |
| `src/i/ib01/ib01nd.rs` | ib01nd | – | dgeqrf and six dormqr calls on dlarf with per-reflector v alloc; mb04od/mb03od; own loops are element copies (ib01nd.rs:34,112-125). |
| `src/i/ib01/ib01pd.rs` | ib01pd | – | dgeqrf/dormqr (dlarf allocs), dtrsm Right at ib01pd.rs:230 (row-strided buffered solve, la/dtrsm.rs:47-56) and dgemm; own loops are copies. |
| `src/i/ib01/ib01px.rs` | ib01px | – | dgelsy reflectors (dlarf) and mb01vd; own loops O(n^2) copy/negate (ib01px.rs:76-111). |
| `src/i/ib01/ib01py.rs` | ib01py | – | dgeqrf/dormqr (dlarf), dtrsm Left (ib01py.rs:167; transposed forms serial) and mb04oy; own loops copies; per-reflector v clone (ib01py.rs:149). |
| `src/i/ib03/ib03ad.rs` | ib03ad | – | Dispatcher around nf01ba/nf01bb Jacobian kernels (other directory); own loops O(n) copies. |
| `src/i/ib03/ib03bd.rs` | ib03bd | – | Dispatcher around nf01be/nf01bf/nf01bs kernels (other directory); own loops O(n) copies. |
| `src/m/mb01/mb01pd.rs` | mb01pd | – | Only decides bounds and calls mb01qd; O(1) around it. |
| `src/m/mb01/mb01td.rs` | mb01td | 0.98x | Per column dtrmv (upper, la level2) plus daxpy; own subdiagonal loop is O(n) strided. Cost sits in dtrmv. |
| `src/m/mb01/mb01wd.rs` | mb01wd | – | dtrmm/dsyrk/mb01zd/mb01yd dominate; combine loop r=a+a^T+beta*r is O(n^2) with transposed strided read. |
| `src/m/mb01/mb01zd.rs` | mb01zd | – | dtrmm dominates; pattern/branchy write-back loop is O(mn) with per-element predicate; minor. |
| `src/m/mb02/mb02cy.rs` | mb02cy | – | dormqr/dlarf Left on contiguous k-row blocks; hyp_rot on strided rows (Row type) is strided by nature. Col type strided buffering via dlarf. |
| `src/m/mb02/mb02dd.rs` | mb02dd | 0.35x | dtrsm Left plus mb02cx/mb02cy; per-iteration to_owned of k x mk block copies add traffic; Col type goes through transposed strided views. |
| `src/m/mb02/mb02ed.rs` | mb02ed | – | dgemm, dtrsm Right (strided kernel), dtrmm, mb02cx/cy; per-iteration to_owned of k x k blocks. |
| `src/m/mb02/mb02fd.rs` | mb02fd | 0.41x | mb02cx/mb02cy plus dtrsm Left; per-iteration to_owned of countr-wide upper triangle then dlacpy. |
| `src/m/mb02/mb02jd.rs` | mb02jd | – | dgeqrf/dorgqr dominate; block_toeplitz from_fn with integer div/mod per element is O(mk*nl). |
| `src/m/mb02/mb02od.rs` | mb02od | 2.09x | dtrcon plus dtrsm; Right side dtrsm is the strided kernel. |
| `src/m/mb02/mb02pd.rs` | mb02pd | – | dgetrf/dgetrs/dgecon/dgerfs; scale_rows loop O(n*nrhs) indexed. Check dgerfs is vectorized. |
| `src/m/mb02/mb02qd.rs` | mb02qd | – | mb03oy/mb03od QR, dtzrzf, dorm2r, dtrsm, dlatzm per row i with Vec copy; scale() closure indexed O(mn). |
| `src/m/mb02/mb02qy.rs` | mb02qy | – | dtrsm, dtzrzf, dormrz; final jpvt permutation per rhs column is O(n*nrhs) gather. |
| `src/m/mb02/mb02xd.rs` | mb02xd | – | dsyrk, dpotrf (lower strided), dpotrs; packing copies are O(n^2). |
| `src/m/mb03/mb03od.rs` | mb03od | 1.75x | dgeqpf plus dlaic1 estimate loop (O(rank^2)); cost in dgeqpf. |
| `src/m/mb03/mb03oy.rs` | mb03oy | – | dlarf Left dominates; per iteration Col allocs (w for idamax, v) and strided row read a[(i,j)]; dnrm2 serial in la. |
| `src/m/mb03/mb03pd.rs` | mb03pd | – | mb04gd RQ dominates; dlaic1 loop O(rank^2) with Col allocs per step. |
| `src/m/mb03/mb03py.rs` | mb03py | – | RQ with row pivoting: dlarf Right on contiguous columns; row swap and vn norms strided; per-iteration Col allocs; dlarfg on strided row. |
| `src/m/mb03/mb03qd.rs` | mb03qd | 1.57x | dtrexc reordering and mb03qy; scalar control flow. |
| `src/m/mb03/mb03vd.rs` | mb03vd | 6.88x | dlarfg + mb04py per reflector (la dot/axpy); Vec collect of v per step. |
| `src/m/mb03/mb03vy.rs` | mb03vy | – | dorghr/dorgqr; dlaset fills. |
| `src/m/mb04/mb04dy.rs` | mb04dy | – | dgebal_scale/dlansy/dlascl; own symmetric scaling loops O(n^2) with strided triangle access. |
| `src/m/mb04/mb04gd.rs` | mb04gd | – | dgerq2/dormr2/dlarf Right on contiguous columns; row swaps and dnrm2 on strided rows; per-step Col to_owned. |
| `src/m/mb04/mb04id.rs` | mb04id | – | dlarfg + dlarf Left on contiguous blocks; v to_owned per i. |
| `src/m/mb04/mb04iy.rs` | mb04iy | – | dlarf/dorm2r; v to_owned per single reflector. |
| `src/m/mb04/mb04jd.rs` | mb04jd | – | dlarf Right on contiguous columns, row-derived v (copy per i); dgelq2/dorml2. |
| `src/m/mb04/mb04kd.rs` | mb04kd | 1.40x | Per-column simd::dot and dger (axpy); 3 small Col allocs per i (v, w, ci) and row-strided c writes; fine for large im, alloc-bound for small. |
| `src/m/mb04/mb04ld.rs` | mb04ld | 1.75x | axpy/dger on contiguous columns; per-i allocs (v, cc, w, ci), dlarfg on strided row. |
| `src/m/mb04/mb04nd.rs` | mb04nd | – | mb04ny (contiguous axpy/dot) per reflector; reflect uses dlarfg on strided row; v to_owned per i. |
| `src/m/mb04/mb04od.rs` | mb04od | – | mb04oy per reflector; dlarfg on column; v to_owned per i. |
| `src/m/mb04/mb04tv.rs` | mb04tv | – | drot_cols on contiguous columns (la drot, vectorized); drotg per rotation. |
| `src/m/mb04/mb04tw.rs` | mb04tw | – | drot_rows strided (la kernel remaining issue) plus drot_cols for Q. |
| `src/m/mb04/mb04ty.rs` | mb04ty | – | Dispatch to mb04tw/mb04tv. |
| `src/m/mb04/mb04vd.rs` | mb04vd | – | Driver for mb04tt/mb04ty/mb04vx. |
| `src/m/mb04/mb04xd.rs` | mb04xd | – | dgeqrf/dgebrd/mb04yd/mb04xy; dlasr Right on contiguous columns. |
| `src/m/mb04/mb04zd.rs` | mb04zd | – | dgemv/dsymv/dsyr2/dlarf dominate; reflect uses serial sum for w.v (simd::dot) and column rotation of U via rot_pair indexed loop O(n); many Col collects per j. |
| `src/m/mb05/mb05my.rs` | mb05my | – | dgebal/dgehrd/dorghr/lahqr/dtrevc; cost in la kernels. |
| `src/m/md03/md03ad.rs` | md03ad | – | Gauss-Newton driver: mb02xd (dsyrk/dpotrf lower strided) and mb02wd; O(n) glue. |
| `src/m/md03/md03ba.rs` | md03ba | – | Wrapper over md03bx. |
| `src/m/md03/md03bb.rs` | md03bb | – | Wrapper over md03by. |
| `src/m/md03/md03bd.rs` | md03bd | – | LM driver; O(n) glue loops; cost in md03bx (dgeqp3/dormqr) and md03by/mb02yd. |
| `src/n/nf01/nf01ad.rs` | nf01ad | – | Driver: tf01mx sequential state recurrence plus nf01ay; cost in nf01ay exp pass and tf01mx matvec per sample, no own loops. |
| `src/n/nf01/nf01bp.rs` | nf01bp | – | LM-parameter loop of O(n) ddot/dnrm2/dtrmv/dgemv; per-iteration Col::from_fn allocs (lines 125,155,162) are small; cost in nf01br/nf01bq. |
| `src/n/nf01/nf01bq.rs` | nf01bq | – | Strided triangular swaps O(n^2) plus per-column mb04ow calls with Col/Mat zeros allocs; dominated by mb04ow rotations (m/ scope). |
| `src/n/nf01/nf01br.rs` | nf01br | – | Block dtrsv/dgemv solves; per-block Vec buffers and strided swap helpers are minor; cost in dtrsv/dgemv kernels. |
| `src/n/nf01/nf01bw.rs` | nf01bw | – | Two dgemv per block (No-trans axpy form, Trans dot form); cost in level2 dgemv kernels. |
| `src/n/nf01/nf01bx.rs` | nf01bx | – | Two dgemv calls (J x then J^T w); cost in level2 dgemv. |
| `src/s/sb01/sb01bd.rs` | sb01bd | – | Real-Schur pole shift: drot_rows strided (la, still scalar), dlaexc, dgees; per block zb/fi Mat allocs small. |
| `src/s/sb01/sb01dd.rs` | sb01dd | – | Rotation chains via drot_rows (strided scalar, la) and drot_cols; gemv_sub inner loop uses indexed y[i] and a[(i,j)] over contiguous column (autovec but bounds-checked) -- small. |
| `src/s/sb02/sb02md.rs` | sb02md | – | dgees(2n)+dtrsen+dgetrf on 2n x 2n; own loops are O(n^2) symmetrization. Cost in dgees/dtrexc/dlaexc. |
| `src/s/sb02/sb02mu.rs` | sb02mu | – | Cost in dgetrf/dgetrs/dgemm (all rewritten); own transposes O(n^2). |
| `src/s/sb02/sb02nd.rs` | sb02nd | 1.52x | dpotrf (Lower still strided indexed; Upper serial sub_dot), dgeqrf/dlarf, dsytrf/dsytrs/dsycon (not vectorized), dpocon explicit inverse O(n^3), mb04kd. Own loops O(m^2). |
| `src/s/sb02/sb02od.rs` | sb02od | – | dgges-style Schur + dtrsen + dgetrf on 2n; own loops O(n^2) copies. |
| `src/s/sb02/sb02pd.rs` | sb02pd | – | Sign iteration: dsytrf+dsytri (O(n^3), not vectorized) per step. Per-iteration s.clone and branchy from_fn/sym closure builds (lines 132-141) O(n^2) minor. |
| `src/s/sb02/sb02qd.rs` | sb02qd | – | Condition/error estimate: dlacon loops over sb03my (see sb03my YES); per-iteration x.to_owned in sb02qd_congr allocs n^2 per call. |
| `src/s/sb02/sb02rd.rs` | sb02rd | – | n2 Schur + dtrsen + mb02pd then sb02qd estimate with ~10 sb03my solves; dominated by dgees/dlaexc and sb03my (the sb10ad timeouts). |
| `src/s/sb02/sb02ru.rs` | sb02ru | – | Hamiltonian build with O(n^2) copies; cost in mb02pd LU and gemm/matmul. |
| `src/s/sb02/sb02sd.rs` | sb02sd | – | Discrete estimate: dgesv, dgees plus dlacon loops over sb03mx (see sb03mx YES). |
| `src/s/sb03/sb03md.rs` | sb03md | – | dgees, mb01rd congruences and dlacon estimate over sb03my/sb03mx; own symmetrize loop is row-write strided O(n^2). |
| `src/s/sb03/sb03od.rs` | sb03od | – | dgees, dgerqf/dgeqrf, dtrmm, dgemm then sb03ou; own sign/zero loops O(n^2). Cost in sb03ot and QR/RQ la kernels. |
| `src/s/sb03/sb03ou.rs` | sb03ou | – | Triangular copies/scaling plus dgerqf; cost in sb03ot. |
| `src/s/sb03/sb03pd.rs` | sb03pd | – | Driver over dgees/sb03mx-sb03od; own loops O(n^2). |
| `src/s/sb03/sb03qd.rs` | sb03qd | – | dgees, dsyr2k, sb03qy/sb03qx estimates (dlacon x sb03my); cost in sb03my (YES). |
| `src/s/sb03/sb03qx.rs` | sb03qx | – | dlacon loop calling sb03my/mx per iteration; per-iteration x.to_owned in sb03qx_congr; cost in sb03my. |
| `src/s/sb03/sb03qy.rs` | sb03qy | 1.27x | dlacon loop with congruence and dsyr2k per iteration, plus tmp Mat alloc; cost in sb03my/sb03mx. |
| `src/s/sb03/sb03rd.rs` | sb03rd | – | dgees, mb01rd congruences, dlacon over sb03my; cost in sb03my. |
| `src/s/sb03/sb03sd.rs` | sb03sd | – | mb01rx/ru, dgemm, sb03sx/sy estimates; cost in sb03mx via dlacon. |
| `src/s/sb03/sb03sx.rs` | sb03sx | – | Thin wrapper over sb03qx_estimate with discrete flag; cost in sb03mx. |
| `src/s/sb03/sb03sy.rs` | sb03sy | – | Thin wrapper over sb03qy_estimate; cost in sb03mx. |
| `src/s/sb03/sb03td.rs` | sb03td | – | dgees, mb01ru, sb03my/mx solve and estimates; cost in sb03my/mx. |
| `src/s/sb03/sb03ud.rs` | sb03ud | – | Driver over dgees plus sb03mx/sb03od-style steps; own loops O(n^2). |
| `src/s/sb04/sb04md.rs` | sb04md | – | dgees, dgehrd, dormhr, gemm; per-column sb04my/mu (axpy). Own triangle swap loop strided O(n^2). |
| `src/s/sb04/sb04nd.rs` | sb04nd | – | Per-column sb04nw dgemv, sb04ny/nx rotations (see regression row), dtrcon; own loops O(n). |
| `src/s/sb04/sb04nv.rs` | sb04nv | – | Two dgemv calls per column plus interleave Vec alloc; cost in dgemv. |
| `src/s/sb04/sb04nw.rs` | sb04nw | – | One dgemv per column; A-case copies a strided row (c.row().to_owned()). |
| `src/s/sb04/sb04od.rs` | sb04od | – | dgges, dtgsyl, gemm congruences with to_owned copies; cost in dgges/dtgsyl. |
| `src/s/sb04/sb04pd.rs` | sb04pd | – | Continuous: dtrsyl (la, dlasy2 strided blocks); discrete: sb04py; plus flip_t from_fn copies O(n^2). Cost in dtrsyl/sb04py. |
| `src/s/sb04/sb04qd.rs` | sb04qd | – | dgees, dgehrd, dormhr, gemm; per-column sb04qy/qu (axpy). |
| `src/s/sb04/sb04rd.rs` | sb04rd | – | Driver over sb04rv/rw rhs build, sb04rx/ry rotations and sb04py; per-column Col::from_fn copy. |
| `src/s/sb08/sb08dd.rs` | sb08dd | – | drot_rows strided (la), dlaexc, tb01ld; sb08dd_move_block allocates to_owned copies and gemm per swap (O(n*nb) copies) minor. |
| `src/s/sb08/sb08fd.rs` | sb08fd | – | drot_rows/drot_cols (row case strided, la) plus shared move_block copies. |
| `src/s/sb08/sb08hd.rs` | sb08hd | – | dtrsm Right side (still strided per-row buffer in la), dgetrf, dgemm. |
| `src/s/sb10/sb10ad.rs` | sb10ad | – | Scan evaluates independent gamma trials serially, each with 2 Riccati solves (sb02rd All = dgees(2n)+dtrsen + sb03my estimates) and dgees; cost in sb03my, dgees/dlaexc. Trials are thread-parallel, not SIMD. |
| `src/s/sb10/sb10dd.rs` | sb10dd | – | 17 dgemm/dsyrk/dtrsm Right (strided) plus dpotrf, dsytrf, sb02od/sb02sd; cost in dtrsm Right/dsytrf/sb02od. |
| `src/s/sb10/sb10ed.rs` | sb10ed | – | Composition of sb10pd/sd/td; cost in sb02od and la. |
| `src/s/sb10/sb10fd.rs` | sb10fd | – | Composition of sb10pd/qd/rd; cost in sb02rd Riccati (dgees, sb03my). |
| `src/s/sb10/sb10hd.rs` | sb10hd | – | Composition of sb10ud/vd/wd; cost in sb02rd. |
| `src/s/sb10/sb10id.rs` | sb10id | – | gemm/dsyrk/dtrsm Right plus sb02rd; cost in Riccati. |
| `src/s/sb10/sb10kd.rs` | sb10kd | – | gemm/dsyrk, dsytrf, dgees, dsyev and sb02od; cost in sb02od and la. |
| `src/s/sb10/sb10md.rs` | sb10md | – | Per-frequency tb05ad (complex solves, other module) and ab13md; own loops O(lendat) with Vec/clone per frequency (line 139-140). |
| `src/s/sb10/sb10qd.rs` | sb10qd | – | Per-gamma: dsytrf+dsycon+dsytri on m1 blocks (not vectorized) and two sb02rd solves; own Mat allocs O(n^2). |
| `src/s/sb10/sb10sd.rs` | sb10sd | – | gemm/dsyrk/dtrsm Right and sb02od/sd; cost in la and Riccati. |
| `src/s/sb10/sb10vd.rs` | sb10vd | – | sb02rd Riccati; own subtraction loops contiguous columns (autovectorize). |
| `src/s/sb10/sb10zd.rs` | sb10zd | – | 24 gemm, dsyev, dpotrf, sb02od; cost in sb02od and la. |
| `src/s/sb10/sb10zp.rs` | sb10zp | – | ab04md/ab07nd bilinear transform; own loop O(n). |
| `src/s/sb16/sb16ad.rs` | sb16ad | – | Driver: tb01kd, sb16ay Grammians (sb03od/ou), ab09ix; cost in sb03ot and QR kernels. |
| `src/s/sb16/sb16ay.rs` | sb16ay | – | ab05qd/ab07nd/sb03od/ou/mb04od calls; own loops O(n^2) copies; cost in sb03ot. |
| `src/s/sb16/sb16bd.rs` | sb16bd | – | gemm and ab09ad/bd/sb08gd/hd calls; own loops tiny. |
| `src/s/sb16/sb16cd.rs` | sb16cd | – | Driver over sb16cy and ab09 reduction; cost in sb03ot and dgees. |
| `src/s/sb16/sb16cy.rs` | sb16cy | – | Calls sb03ou/od Grammian solves; cost in sb03ot. |
| `src/s/sg02/sg02ad.rs` | sg02ad | – | QZ (dgges) plus gemm and mb01 congruences; own copies O(n^2). |
| `src/s/sg03/sg03ad.rs` | sg03ad | – | dgges, mb01rd congruences, sg03ax/ay; Mat::from_fn copies O(n^2); cost in sg03ax/ay. |
| `src/s/sg03/sg03bd.rs` | sg03bd | – | dgges, dgemm, dgeqrf/dgerqf, dtrmm; cost in sg03bv and QR/RQ kernels. |
| `src/s/sg03/sg03bv.rs` | sg03bv | – | Per-block dgemm/dtrmm on nr x kb panels with to_owned and Mat::zeros allocs per block; cost in gemm on skinny panels and dtrmm. |
| `src/t/tb01/tb01md.rs` | TB01MD | 4.29x | dlatzm per reflector, now column dot/axpy. Still unblocked rank-1 level-2 and dlatzm Right allocates w per call; blocked WY would help. |
| `src/t/tb01/tb01nd.rs` | TB01ND | – | Same as tb01md: dlatzm Left/Right per reflector; row-extracted v is O(n) gather only. |
| `src/t/tb01/tb01ud.rs` | TB01UD | – | dormqr x3 per stage (unblocked dlarf) dominate; staircase copy loops are contiguous and fine. mb03oy lives outside t. |
| `src/t/tb01/tb01vd.rs` | TB01VD | – | dtrsm Right (strided per-row buffer), dtrmm, dgemm, dgeqrf, sb03od dominate; short-l loops over wk columns are contiguous but tiny. |
| `src/t/tb01/tb01zd.rs` | TB01ZD | – | dlarf, dgehrd, dormhr, dorgqr: unblocked level-2 reflectors (dlarf Right allocs w per call). Blocked WY via dgemm is the remaining gain. |
| `src/t/tb03/tb03ay.rs` | TB03AY | – | dgemm fine; elementwise subtract loops contiguous. dtrsm Right Upper copies each B row to a buffer and solves strided; column-oriented right solve would fix. |
| `src/t/tb04/tb04bd.rs` | TB04BD | – | Per (i,j) pair tb01zd on fresh a/c copies plus QR eigenvalues; to_owned copies O(n^2) are minor beside tb01zd. |
| `src/t/tg01/tg01cd.rs` | TG01CD | 2.81x | dgeqrf and dormqr x3: unblocked dlarf rank-1 updates; blocked WY would be the remaining gain. |
| `src/t/tg01/tg01dd.rs` | TG01DD | 8.59x | dgerqf and dormrq x3 via dlarf; dlarf Right allocates w per reflector; blocked WY is the remaining gain. |
| `src/la/dgebrd.rs` | dgebrd | – | dlarf/dlarfg; colv/rowv build v via Col::from_fn per step (O(n) alloc, minor). Unblocked, no dgemm. |
| `src/la/dgehrd.rs` | dgehrd | – | dlarf Left/Right, both now column-oriented; unblocked (no dlahr2/dgemm). |
| `src/la/dgelq2.rs` | dgelq2 | – | dlarf Right (column axpys now) and dlarfg on strided row. |
| `src/la/dgelsx.rs` | dgelsx | – | dgeqpf/dlatzm/dtrsm costs; small indexed copy loops O(n*nrhs). |
| `src/la/dgeqlf.rs` | dgeqlf | – | dlarf Left. |
| `src/la/dgeqpf.rs` | dgeqpf | – | dlarf Left; v built by indexed loop per step (minor). |
| `src/la/dgeqr2.rs` | dgeqr2 | – | dlarf Left. |
| `src/la/dgeqrf.rs` | dgeqrf | – | Unblocked dlarf loop; blocked dlarft/dlarfb with dgemm would be the real gain (reorders). |
| `src/la/dgerq2.rs` | dgerq2 | – | dlarf Right. |
| `src/la/dgerqf.rs` | dgerqf | – | dlarf Right. |
| `src/la/dgetri.rs` | dgetri | – | dtrtri and column updates. |
| `src/la/dlaic1.rs` | dlaic1 | – | ddot, now simd::dot. |
| `src/la/dlantr.rs` | dlantr | – | Uses norm_of, which still has per-element closure branches. |
| `src/la/dorghr.rs` | dorghr | – | dorgqr. |
| `src/la/dorgqr.rs` | dorgqr | – | dlarf Left; per-step Col::zeros v copy and indexed column scale (l.26-37) minor. |
| `src/la/dorm2r.rs` | dorm2r | – | dlarf. |
| `src/la/dormhr.rs` | dormhr | – | dlarf. |
| `src/la/dorml2.rs` | dorml2 | – | dlarf. |
| `src/la/dormql.rs` | dormql | – | dlarf. |
| `src/la/dormqr.rs` | dormqr | – | dlarf; unblocked, dlarfb/dgemm would help (reorders). |
| `src/la/dormr2.rs` | dormr2 | – | dlarf. |
| `src/la/dormrq.rs` | dormrq | – | dlarf. |
| `src/la/dormrz.rs` | dormrz | – | dlarz. |
| `src/la/dpotrs.rs` | dpotrs | – | trsv_slice; one of the two solves is the serial-dot transposed case. |
| `src/la/dtrcon.rs` | dtrcon | – | dtrsv (transposed case serial). |
| `src/la/dtrcon.rs` | dpocon | – | faer triangular solves / dtrsv. |
| `src/la/dtrtrs.rs` | dtrtrs | – | trsv_slice; transposed case serial. |
| `src/la/dtzrzf.rs` | dtzrzf | – | dlarz. |

### DONE (107)

| File | Routine | Measured speedup | Reason |
|---|---|---|---|
| `src/a/ab04/ab04md.rs` | ab04md | – | faer LU solve/matmul; final scaling loop is contiguous column pass (ab04md.rs:58) and autovectorizes. |
| `src/a/ab05/ab05md.rs` | ab05md | – | faer matmul blocks and submatrix copies only. |
| `src/a/ab05/ab05nd.rs` | ab05nd | – | faer LU solve and matmul; no scalar loops. |
| `src/a/ab05/ab05rd.rs` | ab05rd | – | dgemm (faer matmul) chain. |
| `src/a/ab05/ab05sd.rs` | ab05sd | – | dgemm dominates; dgetrf/dgetrs/dgecon on p x p; rewritten la kernels apply. |
| `src/a/ab07/ab07nd.rs` | ab07nd | – | dgemm (faer) plus dgetrf/dgetri inverse via dgetrs; matmul dominates. |
| `src/a/ab09/ab09bx.rs` | ab09bx | – | dtrmm via faer matmul dominates; column scaling contiguous. |
| `src/a/ab09/ab09cx.rs` | ab09cx | – | dgemm/dtrmm plus O(n^2) column scalings and copies; no hot scalar loop. |
| `src/a/ab09/ab09dd.rs` | ab09dd | – | dgemm/dgetrf/dgetrs; own O(n^2) copy loop contiguous. |
| `src/a/ab09/ab09hx.rs` | ab09hx | – | Hankel balancing wrapper over ab09ax helpers plus column scaling (ab09hx.rs:121), contiguous; cost in ab09ax_* (see ab09ax). |
| `src/a/ab09/ab09iy.rs` | ab09iy | – | dgemm/dsyev dominate; own loops O(n^2) triangle copies and column scalings (ab09iy.rs:167). |
| `src/a/ab13/ab13bd.rs` | ab13bd | – | dtrmm/dlange and sb03ou; own loops O(n^2). |
| `src/a/ab13/ab13dd.rs` | ab13dd | – | faer eigenvalues/SVD and gain evaluations; own loops (ab13dd.rs:295-320) are O(n^2) assembly per gamma iteration, contiguous. |
| `src/a/ab13/ab13ed.rs` | ab13ed | – | dgees/eigenvalues dominate; O(n) bisection loop. |
| `src/a/ab13/ab13fd.rs` | ab13fd | – | faer eigenvalue scan; O(n) branchy loops. |
| `src/d/dg01/dg01nd.rs` | dg01nd | – | Wrapper over dg01md plus O(n) dg01ny. |
| `src/i/ib01/ib01cd.rs` | ib01cd | – | faer matmul and Schur via tb01wd; O(n^2) copies. |
| `src/m/ma02.rs` | ma02gd | 2.40x | Column swaps via faer swap_cols_idx (contiguous, vectorized). |
| `src/m/ma02.rs` | ma02hd | 2.55x | Per-column lane-chunked all_zero scan; vectorized. |
| `src/m/mb01/mb01rd.rs` | mb01rd | – | Wrapper over mb01ru. |
| `src/m/mb01/mb01ru.rs` | mb01ru | – | Two dgemm calls; from_fn symmetrization and update_triangle are O(n^2). |
| `src/m/mb01/mb01rw.rs` | mb01rw | – | Two dgemm calls; O(n^2) copy loops only. |
| `src/m/mb01/mb01rx.rs` | mb01rx | – | Single dgemm plus triangle update. |
| `src/m/mb01/mb01ry.rs` | mb01ry | 0.85x | Hessenberg mask copy O(n^2) then mb01rx dgemm. |
| `src/m/mb01/mb01sd.rs` | mb01sd | 2.10x | Per-column simd::scal and elementwise zip scaling on contiguous column slices. |
| `src/m/mb01/mb01ud.rs` | mb01ud | – | Hessenberg copy then dgemm. |
| `src/m/mb01/mb01uw.rs` | mb01uw | – | Copy then mb01ud dgemm. |
| `src/m/mb01/mb01xd.rs` | mb01xd | – | Wrapper over mb01xy. |
| `src/m/mb01/mb01xy.rs` | mb01xy | – | dsyrk of triangle copy. |
| `src/m/mb01/mb01yd.rs` | mb01yd | 0.80x | Pattern mask copy O(n^2) then dsyrk. |
| `src/m/mb02/mb02id.rs` | mb02id | – | dgeqrf/dorgqr/dgemm/dtrsm; block_toeplitz from_fn does div/mod per element, O(mk*nl) only. |
| `src/m/mb02/mb02md.rs` | mb02md | – | faer SVD, dgerqf/dormrq, dtrsm; no own hot loops. |
| `src/m/mb02/mb02ny.rs` | mb02ny | 1.02x | O(p) scalar rotation generation then dlasr Right on contiguous columns (vectorized elementwise). |
| `src/m/mb02/mb02ud.rs` | mb02ud | – | dgemm plus mb01sd scaling; mb03ud SVD via faer. |
| `src/m/mb02/mb02vd.rs` | mb02vd | 3.84x | sweep uses contiguous axpy over columns; dgetrf; t buffer allocated once. |
| `src/m/mb03/mb03ny.rs` | mb03ny | 1.00x | Dense SVD via faer (complex copy O(n^2)). |
| `src/m/mb03/mb03sd.rs` | mb03sd | – | faer matmul and eigenvalues; O(n^2) from_fn copies. |
| `src/m/mb03/mb03ud.rs` | mb03ud | – | faer SVD; transposition copy O(n^2). |
| `src/m/mb04/mb04ny.rs` | mb04ny | 2.04x | Contiguous dot/axpy over columns of B; av.to_vec() per call is O(m). |
| `src/m/mb04/mb04oy.rs` | mb04oy | 1.63x | Per column simd::dot and axpy on contiguous B columns; scalar a[j] strided but O(n). |
| `src/m/mb04/mb04py.rs` | mb04py | 1.31x | dot/axpy on contiguous columns; tv alloc O(n). |
| `src/m/mb04/mb04tu.rs` | mb04tu | 0.45x | Bitwise: elementwise rotation on col slices; buffered only if strided (callers are none outside tests). |
| `src/m/mb04/mb04yd.rs` | mb04yd | 1.73x | QR/SVD sweep: rot_cols on contiguous columns, dlasr via mb04yw; O(p) scalar logic. |
| `src/m/mb04/mb04yw.rs` | mb04yw | – | O(p) scalar dlartg recurrence then dlasr Right on contiguous columns (vectorized, pivot match hoisted). |
| `src/m/mb05/mb05nd.rs` | mb05nd | – | Padé/Taylor with faer matmul and dgesv; O(n^2) from_fn. |
| `src/m/mc01/mc01od.rs` | mc01od | – | Inner loops are contiguous slice axpy; autovectorize. |
| `src/m/mc01/mc01pd.rs` | mc01pd | – | Inner loops are contiguous slice axpy; autovectorize. |
| `src/m/mc01/mc01py.rs` | mc01py | – | Inner loops are contiguous slice axpy; autovectorize. |
| `src/m/mc01/mc01qd.rs` | mc01qd | – | Inner loop rq[..] -= q*b[t] contiguous slice; autovectorizes. |
| `src/m/mc01/mc01rd.rs` | mc01rd | 1.15x | Convolution via simd::dot per output coefficient (reorders); short polynomials may favour scalar. |
| `src/m/mc03/mc03nd.rs` | mc03nd | – | dgemm per block; mb04ud/mb04vd/mc03ny carry cost. |
| `src/m/mc03/mc03ny.rs` | mc03ny | – | dtrtrs/dgemm on blocks; to_owned rhs copies per block. |
| `src/n/nf01/nf01bs.rs` | nf01bs | – | dgeqp3/dormqr per block on faer-backed la; O(n^2) copies and prefix dots minor. |
| `src/s/sb04/sb04mu.rs` | sb04mu | 0.99x | Column updates via axpy (pass); per-call d vec allocation O(m^2) and scattered packed fill are minor vs sb04mr. |
| `src/s/sb04/sb04my.rs` | sb04my | 0.78x | Axpy over contiguous columns via with_mat_col (pass); fine. |
| `src/s/sb04/sb04qu.rs` | sb04qu | 0.98x | Axpy accumulate via pass; per-column d vec alloc small. |
| `src/s/sb04/sb04qy.rs` | sb04qy | 1.09x | sub_hess_mul column axpys (pass); allocs t and d Vec per column O(m), compact d O(m^2) per column are minor. |
| `src/s/sb08/sb08gd.rs` | sb08gd | – | dgetrf/dgetrs/dgemm, all vectorized in la. |
| `src/s/sb10/sb10ld.rs` | sb10ld | – | All gemm, dgetrf, dgecon; nothing hand-written. |
| `src/s/sb10/sb10pd.rs` | sb10pd | – | Six gemm calls; no scalar kernels. |
| `src/s/sb10/sb10rd.rs` | sb10rd | – | 27 gemm plus dgetrf/dgetrs/dgecon on small blocks; nothing hand-written. |
| `src/s/sb10/sb10td.rs` | sb10td | – | gemm, dgetrf/dgetrs, dgecon only. |
| `src/s/sb10/sb10ud.rs` | sb10ud | – | SVD/QR on small blocks via la; no hot loops. |
| `src/s/sb10/sb10wd.rs` | sb10wd | – | gemm/LU only. |
| `src/t/tb01/tb01kd.rs` | TB01KD | – | tb01ld plus dtrsyl and three dgemm calls; to_owned copies and zeroing loop are small. |
| `src/t/tb01/tb01ld.rs` | TB01LD | – | Schur reorder is sequential Givens; B and C transforms are faer matmul with one copy each. |
| `src/t/tb01/tb01wd.rs` | TB01WD | – | dgees plus two faer matmuls; nothing else. |
| `src/t/tb04/tb04bv.rs` | TB04BV | – | Contiguous slice axpy and max-abs fold per entry; entry count small, bounds checks only. |
| `src/t/tb04/tb04bw.rs` | TB04BW | – | Contiguous slice axpy per entry; short, already faster than Fortran. |
| `src/t/tf01/tf01od.rs` | TF01OD | 18.10x | Bitwise. Column copy_from_slice and one copy_within per column; memory bound. |
| `src/t/tf01/tf01pd.rs` | TF01PD | 21.00x | Bitwise. Same column copy/copy_within structure; memory bound. |
| `src/t/tg01/tg01ed.rs` | TG01ED | – | Two dgesvd_full plus faer matmuls; zeroing loops contiguous. Cost in dgesvd (VIA-LA, elsewhere). |
| `src/t/tg01/tg01wd.rs` | TG01WD | – | dgges plus two faer matmuls; cost in dgges (VIA-LA, elsewhere). |
| `src/la/aux.rs` | dlacpy | – | Per-column range copy_from_slice. |
| `src/la/aux.rs` | dlaset | – | Per-column fill. |
| `src/la/aux.rs` | dlascl | – | Per-column simd::scal. |
| `src/la/dgecon.rs` | dgecon | – | Solves via simd::axpy/dot on lu column slices. |
| `src/la/dgeev.rs` | dgeev_eig | – | faer eigen solver. |
| `src/la/dgelss.rs` | dgelss | – | faer SVD. |
| `src/la/dger.rs` | dger | – | Per-column simd::axpy. |
| `src/la/dgesvd.rs` | dgesvd | – | faer SVD. |
| `src/la/dgesvd.rs` | dgesvd_full | – | faer SVD. |
| `src/la/dgesvd.rs` | dgesvd_values | – | faer SVD. |
| `src/la/dgges.rs` | dgges | – | faer QZ. |
| `src/la/dlange.rs` | dlange | – | Max/One/Inf on column slices with 8-lane abs_sum; Frobenius delegated to norm_of. |
| `src/la/dlaqge.rs` | dlaqge | – | Per-column slice scaling; match is per column, not per element. |
| `src/la/dlarf.rs` | dlarf | – | Left dot+axpy, Right column axpys into w; vectorized (Left dot reorders). |
| `src/la/dlarfg.rs` | dlarfg | – | faer norm_l2 and scal. |
| `src/la/dlarfx.rs` | dlarfx | – | Same scheme as dlarf. |
| `src/la/dlarz.rs` | dlarz | – | Column dot/axpy both sides. |
| `src/la/dlatzm.rs` | dlatzm | – | Column dot/axpy both sides. |
| `src/la/drot.rs` | drot | – | Slice rot kernel autovectorizes; strided buffered. |
| `src/la/drot.rs` | drot_cols | – | Column split + drot slices. |
| `src/la/dsyev.rs` | dsyev | – | faer. |
| `src/la/dsyev.rs` | dsyevx_range | – | faer. |
| `src/la/dsymv.rs` | dsymv | – | Column axpy + simd::dot; final y loop has beta branch inside but O(n). |
| `src/la/dsyr2.rs` | dsyr2 | – | Per-column zipped slice update, bit-exact. |
| `src/la/dtrtri.rs` | dtrtri | – | col_axpy + scal on column slices. |
| `src/la/level1.rs` | ddot | – | simd::dot on contiguous slices; strided inputs copied (col_slice). |
| `src/la/level1.rs` | daxpy | – | simd::axpy; strided y buffered, acceptable for O(n). |
| `src/la/level1.rs` | dcopy | – | faer copy_from. |
| `src/la/level1.rs` | dscal | – | simd::scal. |
| `src/la/level1.rs` | dswap | – | swap_with_slice when contiguous; strided fallback indexed but inherently strided. |
| `src/la/level2.rs` | dtrmv | – | Column axpy / simd::dot over slices; only strided-a column copies remain (see mat_col risk). |
| `src/la/simd.rs` | dot | – | 8-lane chunked reduction autovectorizes on stable; reorders sum by design. |
| `src/la/simd.rs` | axpy | – | Zipped slice loop autovectorizes, bit-exact. |
| `src/la/simd.rs` | scal | – | Slice loop autovectorizes, bit-exact. |

### NO (147)

| File | Routine | Measured speedup | Reason |
|---|---|---|---|
| `src/a/ab05/ab05od.rs` | ab05od | – | Block assembly of output; memory-bound copies. |
| `src/a/ab05/ab05pd.rs` | ab05pd | – | Block assembly copies; memory-bound. |
| `src/a/ab05/ab05qd.rs` | ab05qd | – | Bitwise case: block assembly copies only; memory-bound. |
| `src/a/ab08/ab08md.rs` | ab08md | – | Thin wrapper over ab08nx. |
| `src/a/ab09/ab09jx.rs` | ab09jx | – | Bitwise: O(n) eigenvalue domain checks with branches. |
| `src/a/ab13/ab13ad.rs` | ab13ad | – | Delegates; no loops. |
| `src/a/ab13/ab13ax.rs` | ab13ax | – | R*S triangular product (ab13ax.rs:58-69) is O(n^3/6) contiguous column axpy; sb03ou and mb03ud dominate. Could be dtrmm. |
| `src/a/ab13/ab13dx.rs` | ab13dx | – | Sequential Hessenberg complex LU plus faer SVD. |
| `src/a/ag07/ag07bd.rs` | ag07bd | – | Bitwise: block assembly copies only. |
| `src/b/bb01/bb01ad.rs` | bb01ad | – | Example data generator: parsing and O(n^2) element fills with powi; data-gen bound. |
| `src/b/bb02/bb02ad.rs` | bb02ad | – | Example data generator: parsing and O(n^2) element fills with powi; data-gen bound. |
| `src/b/bb03/bb03ad.rs` | bb03ad | – | Example data generator: parsing and O(n^2) element fills with powi; data-gen bound. |
| `src/b/bb04/bb04ad.rs` | bb04ad | – | Example data generator: parsing and O(n^2) element fills with powi; data-gen bound. |
| `src/b/bd01/bd01ad.rs` | bd01ad | – | Example data generator: parsing and O(n^2) element fills with powi; data-gen bound. |
| `src/b/bd02/bd02ad.rs` | bd02ad | – | Example data generator: parsing and O(n^2) element fills with powi; data-gen bound. |
| `src/d/de01/de01od.rs` | de01od | – | O(n) mirrored post-processing with dladiv after two dg01md FFTs (vectorized); negligible. |
| `src/d/df01/df01md.rs` | df01md | – | O(n) with one libm sin per element; vector sin changes bits. |
| `src/d/dg01/dg01ny.rs` | dg01ny | – | O(n) twiddle recurrence with serial dependency. |
| `src/d/dk01/dk01md.rs` | dk01md | – | O(n) with libm cos per element; vector cos changes bits. |
| `src/f/fd01/fd01ad.rs` | fd01ad | – | Givens recurrences along filter order; sequential. |
| `src/i/ib01/ib01ad.rs` | ib01ad | – | Driver chaining ib01md/nd/od; no loops. |
| `src/i/ib01/ib01od.rs` | ib01od | – | Bitwise: O(n) singular value gap scan with log10. |
| `src/i/ib01/ib01oy.rs` | ib01oy | – | Bitwise: console I/O. |
| `src/m/ma01.rs` | ma01 | – | O(1) complex square root. |
| `src/m/ma02.rs` | ma02cd | – | Pertranspose swaps along diagonals, strided by nature. |
| `src/m/ma02.rs` | ma02fd | – | O(1) scalar hyperbolic rotation setup. |
| `src/m/mb02/mb02rd.rs` | mb02rd | – | Hessenberg LU solve: per-pivot row ops over nrhs are strided and O(n*nrhs); dtrsm does heavy part. |
| `src/m/mb02/mb02sd.rs` | mb02sd | – | Hessenberg LU: row update j+1 -= l*row j is strided O(n^2) total. |
| `src/m/mb02/mb02sz.rs` | mb02sz | – | Complex Hessenberg LU; strided row updates, O(n^2). |
| `src/m/mb02/mb02uu.rs` | mb02uu | – | O(n^2) substitution on strided rows; small. |
| `src/m/mb03/mb03md.rs` | mb03md | 1.29x | Bisection driver, O(n) per step, serial recurrences in mb03nd. |
| `src/m/mb03/mb03my.rs` | mb03my | 1.04x | O(n) min of abs; bitwise case, tiny; indexing via ColRef. |
| `src/m/mb03/mb03nd.rs` | mb03nd | – | Sturm sequence recurrence is serial (division chain). |
| `src/m/mb03/mb03qx.rs` | mb03qx | – | O(n) eigenvalue extraction via dlanv2. |
| `src/m/mb03/mb03rx.rs` | mb03rx | – | Reordering control flow around dtrexc. |
| `src/m/mb03/mb03wx.rs` | mb03wx | – | O(n*p) scalar product; 2x2 eigenvalues. |
| `src/m/mc01/mc01md.rs` | mc01md | – | Synthetic division recurrence is serial (q[i] depends on q[i+1]). |
| `src/m/mc01/mc01nd.rs` | mc01nd | – | Horner evaluation: serial recurrence. |
| `src/m/mc01/mc01sd.rs` | mc01sd | – | Bitwise; scaling/rank recurrences, O(n). |
| `src/m/mc01/mc01sw.rs` | mc01sw | – | Bitwise scalar normalization O(1). |
| `src/m/mc01/mc01sx.rs` | mc01sx | – | Bitwise O(n) max/min scan. |
| `src/m/mc01/mc01sy.rs` | mc01sy | – | Bitwise scalar. |
| `src/m/mc01/mc01td.rs` | mc01td | – | Routh scheme, serial recurrences. |
| `src/m/mc01/mc01vd.rs` | mc01vd | – | Scalar quadratic roots, O(1). |
| `src/m/mc01/mc01wd.rs` | mc01wd | – | Serial quadratic factor recurrence. |
| `src/m/mc03/mc03nx.rs` | mc03nx | – | Pencil construction copies O(n^2) once. |
| `src/m/md03/md03bf.rs` | md03bf | – | Fixed 15-element test function. |
| `src/n/nf01/nf01ba.rs` | nf01ba | – | Dispatch wrapper plus O(nsmp) error and norm sums. |
| `src/n/nf01/nf01bb.rs` | nf01bb | – | Dispatch wrapper; O(nsmp*l) error subtraction on contiguous columns. |
| `src/n/nf01/nf01be.rs` | nf01be | – | Dispatch wrapper over nf01b_common. |
| `src/n/nf01/nf01bf.rs` | nf01bf | 0.99x | Dispatch wrapper over nf01b_wiener. |
| `src/s/sb01/sb01bx.rs` | sb01bx | – | Bitwise case; O(n) scalar scan, sequential. |
| `src/s/sb01/sb01by.rs` | sb01by | – | n is 1 or 2; tiny Householder/rotation work on a few columns, below SIMD break-even. |
| `src/s/sb01/sb01fy.rs` | sb01fy | – | n is 1 or 2; tiny. |
| `src/s/sb02/sb02cx.rs` | sb02cx | – | Bitwise scalar select function. |
| `src/s/sb02/sb02mr.rs` | sb02mr | – | Bitwise scalar select function. |
| `src/s/sb02/sb02ms.rs` | sb02ms | – | Bitwise scalar select function. |
| `src/s/sb02/sb02mv.rs` | sb02mv | – | Bitwise scalar select function. |
| `src/s/sb02/sb02mw.rs` | sb02mw | – | Bitwise scalar select function. |
| `src/s/sb02/sb02ou.rs` | sb02ou | – | Bitwise scalar select function. |
| `src/s/sb02/sb02ov.rs` | sb02ov | – | Bitwise scalar select function. |
| `src/s/sb02/sb02ow.rs` | sb02ow | – | Bitwise scalar select function. |
| `src/s/sb02/sb02ox.rs` | sb02ox | – | Bitwise scalar select function. |
| `src/s/sb03/sb03mu.rs` | sb03mu | – | Fixed 2x2/4x4 solve with scaling checks; tiny sequential. |
| `src/s/sb03/sb03mv.rs` | sb03mv | – | Fixed 2x2 solve; tiny. |
| `src/s/sb03/sb03mw.rs` | sb03mw | – | Fixed 2x2 solve; tiny. |
| `src/s/sb03/sb03ov.rs` | sb03ov | – | Tiny scalar helper. |
| `src/s/sb03/sb03oy.rs` | sb03oy | 0.95x | 2x2 Schur-block solve with scaling logic; tiny sequential. |
| `src/s/sb04/sb04px.rs` | sb04px | 1.24x | Fixed 2x2/4x4 dense solve with scaling checks; tiny sequential. |
| `src/s/sb06/sb06nd.rs` | sb06nd | 2.37x | Staircase Householder chain via dlarfg/dlatzm on small kcur blocks; sequential dependency (dlatzm already SIMD). |
| `src/s/sb08/sb08cd.rs` | sb08cd | – | O(n) polynomial recurrences, sequential. |
| `src/s/sb08/sb08ed.rs` | sb08ed | – | Tiny scalar helper. |
| `src/s/sb08/sb08md.rs` | sb08md | – | O(n^2) polynomial spectral factorization recurrences, 30 iterations of short strided-by-2 loops. |
| `src/s/sb08/sb08my.rs` | sb08my | – | O(n^2) polynomial helper, short loops. |
| `src/s/sb08/sb08nd.rs` | sb08nd | – | O(n^2) polynomial recurrences, sequential. |
| `src/s/sb08/sb08ny.rs` | sb08ny | – | O(n^2) polynomial helper, short loops. |
| `src/s/sb10/sb10yd.rs` | sb10yd | – | Frequency-response fitting: O(lendat) sqrt/atan loops, scalar bookkeeping and dgelsy; trig-bound. |
| `src/s/sg03/sg03bu.rs` | sg03bu | – | Tiny scalar helper. |
| `src/s/sg03/sg03bx.rs` | sg03bx | – | Fixed 2x2 block generalized solves with scaling; tiny sequential. |
| `src/s/sg03/sg03by.rs` | sg03by | – | Tiny scalar helper. |
| `src/t/tb01/tb01pd.rs` | TB01PD | – | Orchestrator over tb01id, tb01ud, tb01xd, ab07md; no hot loop. |
| `src/t/tb03/tb03ad.rs` | TB03AD | – | Orchestrator of tb01id, tb01ud, tb03ay; own loops are small copies. |
| `src/t/tb04/tb04ad.rs` | TB04AD | – | Dispatcher around tb04ay, tb01xd, ab07md plus transposes. |
| `src/t/tb04/tb04bx.rs` | TB04BX | – | One LU solve (mb02sd/mb02rd, other dir) plus O(n) scalars; serial dot of length ip trivial. |
| `src/t/tb04/tb04cd.rs` | TB04CD | – | Wrapper over tb01id and per-pair QR eigenvalue sweep; control bound. |
| `src/t/tc01/tc01od.rs` | TC01OD | – | Bitwise transposes via to_owned; memory bound, no arithmetic. |
| `src/t/td03/td03ad.rs` | TD03AD | – | Wrapper over td03ay, tb03ad, tb01xd, ab07md; copies only. |
| `src/t/td03/td03ay.rs` | TD03AY | – | O(n*p) coefficient scatter and idamax-style scan; control bound. |
| `src/t/td04/td04ad.rs` | TD04AD | – | Wrapper over td03ay and tb01pd; copies only. |
| `src/t/td05/td05ad.rs` | TD05AD | – | Single-frequency scalar Horner; sequential O(degree). |
| `src/t/tg01/tg01hd.rs` | TG01HD | – | Thin wrapper calling tg01hx twice. |
| `src/t/tg01/tg01id.rs` | TG01ID | – | Wrapper; E transpose swap is one O(n^2) strided pass, negligible beside tg01hx. |
| `src/t/tg01/tg01jd.rs` | TG01JD | 0.61x | Orchestrator over tg01ad, tg01hx, ab07md; copies only. |
| `src/u/ud01/fortran_io.rs` | fortran_io | – | Text parsing/I/O; string-bound. |
| `src/u/ud01/ud01bd.rs` | ud01bd | – | Text parsing/I/O; string-bound. |
| `src/u/ud01/ud01cd.rs` | ud01cd | – | Text parsing/I/O; string-bound. |
| `src/u/ud01/ud01dd.rs` | ud01dd | – | Text parsing/I/O; string-bound. |
| `src/u/ud01/ud01md.rs` | ud01md | – | Text parsing/I/O; string-bound. |
| `src/u/ud01/ud01nd.rs` | ud01nd | – | Text parsing/I/O; string-bound. |
| `src/aux.rs` | delctg | – | Constant true. |
| `src/aux.rs` | select | – | Constant true. |
| `src/error.rs` | Error | – | Error type only. |
| `src/la/dgebal.rs` | dgebal | – | Iterative balancing with row-strided sums and control flow; O(n^2) per sweep. |
| `src/la/dgebal.rs` | dgebal_scale | – | Same balancing loop. |
| `src/la/dgeequ.rs` | dgeequ | – | One-pass min/max scan, memory-bound. |
| `src/la/dgees.rs` | dgees | – | Francis sweeps with 3-element reflectors, sequential bulge chase. |
| `src/la/dhseqr.rs` | dlahqr | – | Sequential double-shift bulge chasing, 3-element reflectors. |
| `src/la/dhseqr.rs` | dhseqr_eig | – | Wrapper over dlahqr. |
| `src/la/dlacn2.rs` | dlacn2 | – | O(n) estimator, callback-dominated. |
| `src/la/dlacon.rs` | dlacon | – | Same. |
| `src/la/dladiv.rs` | dladiv | – | O(1). |
| `src/la/dlaexc.rs` | dlaexc | – | Tiny block swap. |
| `src/la/dlag2.rs` | dlag2 | – | 2x2. |
| `src/la/dlaln2.rs` | dlaln2 | – | 2x2. |
| `src/la/dlamch.rs` | dlamch | – | Constants. |
| `src/la/dlanv2.rs` | dlanv2 | – | 2x2. |
| `src/la/dlapy2.rs` | dlapy2 | – | O(1). |
| `src/la/dlapy3.rs` | dlapy3 | – | O(1). |
| `src/la/dlarnv.rs` | dlarnv | – | Sequential LCG. |
| `src/la/dlartg.rs` | dlartg | – | O(1). |
| `src/la/dlasr.rs` | dlasr | – | Right is vectorized; Left per-column rotation chain is a serial dependency, interchange gives row-strided access; little left. |
| `src/la/dlasv2.rs` | dlasv2 | – | 2x2. |
| `src/la/dlasy2.rs` | dlasy2 | – | Fixed tiny solve. |
| `src/la/dlatrs.rs` | dlatrs | – | Overflow-guarded sequential solve; cnorm init indexed O(n^2) once. |
| `src/la/dnrm2.rs` | dnrm2 | – | Scaled ssq recurrence serial with divisions; bit pattern required. |
| `src/la/dpttrf.rs` | dpttrf | – | O(n) recurrence. |
| `src/la/dpttrs.rs` | dpttrs | – | O(n) recurrence per rhs. |
| `src/la/drotg.rs` | drotg | – | O(1) scalar. |
| `src/la/dsycon.rs` | dsycon | – | Callback-dominated. |
| `src/la/dsycon_est.rs` | dsycon_est | – | Callback-dominated. |
| `src/la/dsytrf.rs` | dsytrf | – | Bunch-Kaufman, branchy, strided interchanges. |
| `src/la/dsytri.rs` | dsytri | – | Pivoted 1x1/2x2, control-bound. |
| `src/la/dtgex2.rs` | dtgex2 | – | Tiny blocks. |
| `src/la/dtgsen.rs` | dtgsen | – | Control-bound driver. |
| `src/la/dtgsy2.rs` | dtgsy2 | – | Fixed small Kronecker solves. |
| `src/la/dtgsy2.rs` | dtgsyl_job | – | Same. |
| `src/la/dtgsyl.rs` | dtgsyl | – | Block loops, short. |
| `src/la/dtrexc.rs` | dtrexc | – | Control-bound. |
| `src/la/dtrsen.rs` | dtrsen | – | Control-bound. |
| `src/la/dtrsyl.rs` | dtrsyl | – | 1x1/2x2 blocks, short dots. |
| `src/la/idamax.rs` | idamax | – | O(n) first-max argmax, indexed but tiny; chunked max possible but low gain. |
| `src/la/level3.rs` | triangle | – | Allocation-bound masked copy used only by dtrmm; remove with dtrmm fix. |
| `src/la/zgecon.rs` | zgecon | – | Few estimator iterations, complex scalar. |
| `src/la/zgecon.rs` | zlange_one | – | O(n^2) once. |
| `src/la/zlacn2.rs` | zlacn2 | – | O(n) estimator. |
| `src/lib.rs` | (module root) | – | Module declarations only. |
| `src/types.rs` | (enums) | – | Type definitions only. |

