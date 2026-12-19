# SIMD throughput evaluation

Each routine file in `src/` was read, and its inner loops were judged for whether explicit SIMD work would raise throughput. These are judgments from reading the code, not measurements. Nothing was built or benchmarked for this page. The Rust/Fortran ratio is taken at the largest benchmarked size from `docs/benchmark.html`; above 1 means Rust is slower.

Verdicts:

- **YES-KERNEL**: the routine has its own hot inner loop that does not vectorize today.
- **VIA-LA**: the cost is in the `src/la` kernels, so the routine speeds up only if those kernels do.
- **ALREADY**: the work is already vectorized, either in faer or in contiguous loops the compiler already vectorizes.
- **NO**: SIMD will not help. The work is scalar, sequential, tiny, strided, or bound by I/O or data generation.

| Verdict | Rows |
|---|---|
| YES-KERNEL | 58 |
| VIA-LA | 128 |
| ALREADY | 99 |
| NO | 219 |

## Findings

1. **The `src/la` kernels are the main lever.** 128 routines are VIA-LA. The kernels that matter, in order:
   - `dlarf` / `dlarfx` / `dlarz`: these sit under every Householder routine.
   - `dtrsm` / `dtrsv`: row-dot solves that allocate a `Vec` for each column.
   - The `dgemv` / `dtrmv` transpose branch.
   - `dgetrf` / `dgetrs` / `dpotrf`.
   - `dsymv` and `dlasr`, which have a `match` inside the inner loop.
   - `drot` on rows.
2. **Some fixes keep bit-exact output.** Most of these are rewrites to slice loops, which the compiler then vectorizes on its own. They need no intrinsics.
   - **Slice rewrites:** `daxpy`, `dscal`, `dswap`, `dger`, `dsyr2`, `drot_cols`, the trailing update in `dgetrf`, and `dlacpy` / `dlaset` / `dlascl`. These are elementwise loops that currently index through faer with bounds checks.
   - **Loop interchange:** this puts the SIMD lanes across independent rows or columns, so each output keeps its own sequential sum. It applies to `dtrsm` across right-hand-side columns, `dlarf` in the Right case, and `mb02vd`, `mc03md`, `mb04ny`, `mb04ld`, `mb05od`, `nf01ay` and `nf01by`.
3. **Other fixes change bits.** Vectorizing a single serial dot product needs several accumulators. That reorders the floating-point sum, so results no longer bit-match Fortran. This affects `ddot`, the `dgemv` transpose branch, the `dlarf` Left case, the `dpotrf` dots, `sb02oy`, and the abs-sums in `tb01id`. Doing these needs a decision to accept output that differs from Fortran within rounding.
4. **The largest slowdowns are not SIMD problems.**
   - `tf01od` / `tf01pd` (about 19–20x slower) are block copies, limited by per-block overhead.
   - `tb01xd` / `tb01yd` (about 7x slower) are strided permutations.
   - `sb02mu` (about 12x slower) is dominated by its factorization calls.
   - `sb06nd` and `sb10ld` (about 4x slower) are also driven by factorization calls or by block- and stride-bound code. Reviewers found no SIMD-addressable kernel in them.

   These need algorithmic or allocation fixes.

## Per-routine results

### YES-KERNEL (58)

| File | Routine | Rust/Fortran (n) | Reason |
|---|---|---|---|
| `src/a/ab13/ab13md.rs` | ab13md | 0.68 (16) | Complex scalar loops: g20 product (mt*n^3 c64 multiply-add, strided finv row access) and zpz O(n^3); matmul swap reorders sums. Eigen calls are faer. |
| `src/d/dg01/dg01od.rs` | dg01od | 1.39 (1024) | Hartley/FFT butterfly while-loops in a_! macro: ascending p/q and descending r/s streams, interleaved cos/sin weights; elementwise, no reduction, bits preserved. |
| `src/m/ma02.rs` | ma02gd | 2.32 (1024) | Column interchange swaps over contiguous columns via bounds-checked indexed loop; elementwise, bit-exact, 2.3x slower than Fortran. |
| `src/m/ma02.rs` | ma02hd | 1.63 (1024) | Early-exit scan with per-element branchy predicate; restructure per-column ranges and use SIMD compare; bit-exact. |
| `src/m/mb01/mb01sd.rs` | mb01sd | 1.66 (1024) | Row/column scaling loop a[i,j]*=r[i]*c[j] over contiguous columns, bounds-checked with per-element job match; elementwise, bit-exact. |
| `src/m/mb01/mb01vd.rs` | mb01vd | 1.52 (16) | Kronecker product inner ib loop over contiguous c/ob columns with per-element alpha/beta branches; elementwise, bit-exact. |
| `src/m/mb02/mb02uv.rs` | mb02uv | 0.92 (256) | Complete-pivoting LU: rank-1 update inner p loop a[p,q]-=l*u on contiguous columns, bounds-checked; elementwise, bit-exact. |
| `src/m/mb02/mb02vd.rs` | mb02vd | 2.02 (256) | Row-wise triangular solves b[r,k]*a[j,k]: strided serial dots per row r; interchange so lanes run over r (contiguous), bit-exact. |
| `src/m/mb02/mb02yd.rs` | mb02yd | 0.64 (256) | Givens elimination loop for i in k..n rotating r[i,k] and w[i] over contiguous column, O(n^3); elementwise, bit-exact. |
| `src/m/mb04/mb04kd.rs` | mb04kd | 0.90 (256) | w[j]=sum_q a[q,j]*v[q] column dots per j: serial reduction (O(n^2 p)); lanes across columns keeps bits, vectorizing the dot reorders FP. |
| `src/m/mb04/mb04ld.rs` | mb04ld | 1.13 (256) | w[j]=sum_q a[j,q]*v[q] with lanes over contiguous j and q outer: bit-exact SIMD via loop interchange; plus dger. |
| `src/m/mb04/mb04ny.rs` | mb04ny | 1.86 (1024) | sum over k of v[k]*b[j,k] with lanes over contiguous rows j (outer j,inner k strided); interchange gives bit-exact SIMD, O(mn). |
| `src/m/mb04/mb04oy.rs` | mb04oy | 0.86 (1024) | Contiguous column dot sum_k v[k]*b[k,j] is a serial reduction (reordering changes bits) and rank-1 update autovectorizes poorly with bounds checks. |
| `src/m/mb04/mb04py.rs` | mb04py | 0.22 (1024) | Left: serial column dot then update; Right: row dots strided, interchange to lanes over i gives bit-exact SIMD. |
| `src/m/mb04/mb04tu.rs` | mb04tu | 0.81 (1024) | Elementwise plane rotation over two vectors, bounds-checked loop; O(n) per call but a level-1 kernel, bit-exact. |
| `src/m/mb04/mb04yd.rs` | mb04yd | 0.98 (1024) | rot_cols applies each bidiagonal QR rotation to U and V over all rows (contiguous), O(n^2) per sweep; elementwise, bit-exact. |
| `src/m/mb05/mb05od.rs` | mb05od | 0.65 (128) | Own triple loops s+=a[i,l]*a[l,j] (row-strided serial dots) for matrix powers; interchange gives contiguous, bit-exact lanes over i. |
| `src/m/mc01/mc01rd.rs` | mc01rd | 0.90 (1024) | Convolution coefficient p[i]=sum p1[j]*p2[i-j] via iterator sum: serial reduction; SIMD reorders FP. |
| `src/m/mc03/mc03md.rs` | mc03md | 2.79 (1024) | Polynomial-matrix product triple loop s+=a[j,l]*b[l,h] with row-strided a; interchange (lanes over j) gives bit-exact SIMD, or dgemm (reorders). |
| `src/n/nf01/nf01ay.rs` | nf01ay | 1.32 (1024) | inner dot s += w[p+j*nz]*z[(i,p)] strides z by row; vectorizing across samples i (z column contiguous) is bit-exact. exp() per sample/neuron dominates, needs SIMD exp |
| `src/n/nf01/nf01bd.rs` | nf01bd | 0.54 (1024) | finite-difference Jacobian column fill and jte dot t+=j[r,k]*e[r] (serial reduction, strided via indexed access); jte dot reorders FP; remainder is nf01ad calls |
| `src/n/nf01/nf01by.rs` | nf01by | 1.03 (1024) | s += z[k,l]*wb[i*nz+l] dot per sample is row-strided; reorder loops to axpy across samples k (bit-exact), then tanh via exp; plus J column fill j[:,il]=jib*z[:,l] |
| `src/s/sb02/sb02mt.rs` | sb02mt | 0.00 (1024) | g += t*b[:,k] and q += t*l[:,k] triple loops (O(n^2 m)) axpy over contiguous column via indexed access; bit-exact |
| `src/s/sb02/sb02oy.rs` | sb02oy | 1.03 (128) | Q^T Q and R^T R products via per-element column dot (0..k).map(q[k,i]*q[k,j]).sum(); serial reduction, O(n^2 p); better as dsyrk; reorders FP if vectorized |
| `src/s/sb04/sb04mu.rs` | sb04mu | 1.16 (512) | column update c[:,i] -= b[i,j]*ci and d += s*c[:,i] are axpy over contiguous rows via bounds-checked indexing; bit-exact if vectorized |
| `src/s/sb04/sb04my.rs` | sb04my | 0.69 (1024) | column update c[:,i] -= b[i,j]*ci and d += s*c[:,i] are axpy over contiguous rows via bounds-checked indexing; bit-exact if vectorized |
| `src/s/sb04/sb04qu.rs` | sb04qu | 1.14 (256) | column update c[:,i] -= b[i,j]*ci and d += s*c[:,i] are axpy over contiguous rows via bounds-checked indexing; bit-exact if vectorized |
| `src/s/sb04/sb04qy.rs` | sb04qy | 1.04 (256) | column update c[:,i] -= b[i,j]*ci and d += s*c[:,i] are axpy over contiguous rows via bounds-checked indexing; bit-exact if vectorized |
| `src/t/tb01/tb01id.rs` | TB01ID | 1.21 (256) | Balancing sweep: column abs-sum reductions (a[(j,i)].abs() serial sum) O(n^2)/sweep; SIMD sum reorders FP; row sums strided. Max parts exact. |
| `src/t/tb01/tb01ty.rs` | TB01TY | 0.95 (1024) | Per-column abs-sum then scale (O(nm)); column sum is serial reduction, reorder changes bits; row mode strided. Weak: ratio ~0.95. |
| `src/la/aux.rs` | dlacpy/dlaset/dlascl | – | Per-element in_part branch and indexed access in O(mn) loops; hoist to per-column ranges and slices to vectorize; bit-identical. |
| `src/la/dgecon.rs` | dgecon | – | Estimator solves use axpy loops on lu columns with indexing (bit-safe) and transposed dots (reorder changes bits); few iterations. |
| `src/la/dgeqp3.rs` | dgeqp3 | – | Inline reflector application: per-column dot and axpy on indexed a (contiguous column, bit-safe axpy; dot reorder changes bits); pivot swaps strided. |
| `src/la/dger.rs` | dger | – | Rank-1 update a[(i,j)]+=x[i]*t per column with bounds checks; column slices vectorize; bit-identical. |
| `src/la/dgesv.rs` | dgesv | – | Own LU with rank-1 update a[(i,j)]-=l*u over contiguous column (bit-safe), plus column-axpy solves; indexed access blocks vectorization. |
| `src/la/dgetrf.rs` | dgetrf | – | Trailing rank-1 update a[(i,c)]-=a[(i,j)]*u over contiguous column is hot O(n^3); bit-safe elementwise; indexed access limits autovec; pivot search and row swap are strided. |
| `src/la/dgetrs.rs` | dgetrs | – | No-trans solves are column axpys on indexed lu/b (bit-safe); trans solves are serial dots (reorder changes bits); row swaps strided. |
| `src/la/dlange.rs` | dlange/norm_of | – | Per-element closure with branches; Max/One column loops contiguous; sums reorder would change bits, Max is bit-safe; Frobenius is serial hypot chain. |
| `src/la/dlaqge.rs` | dlaqge | – | O(mn) scaling a[(i,j)]*=r[i]*c[j] over contiguous columns, indexed; vectorizable and bit-identical. |
| `src/la/dlarf.rs` | dlarf | – | Hot for all QR/Hessenberg: serial dot (w) and axpy over indexed c; Left column loops contiguous, Right is row-strided; dot reorder changes bits, axpy does not. |
| `src/la/dlarfx.rs` | dlarfx | – | Same as dlarf: Left per-column dot plus axpy contiguous; Right is row-strided; dot reorder changes bits. |
| `src/la/dlarz.rs` | dlarz | – | Per-row dot and axpy over v with indexed access, transposed in Left case; serial dot reorder changes bits. |
| `src/la/dlasr.rs` | dlasr | – | Plane rotation sweeps over columns, inner loop over i contiguous but match on pivot inside loop and indexed; hoist and slice; bit-identical. |
| `src/la/dlatzm.rs` | dlatzm | – | Per-column dot plus rank-1 update of c2; Right case strided; dot reorder changes bits. |
| `src/la/dpotrf.rs` | dpotrf | – | O(n^3) dot products with idx closure; Upper dots are contiguous column but serial reduction (reorder changes bits), Lower is strided; no vectorization now. |
| `src/la/drot.rs` | drot/drot_rows/drot_cols | – | Elementwise plane rotation through indexed access; contiguous slices vectorize for drot and drot_cols, drot_rows is strided; bit-identical. |
| `src/la/dsymv.rs` | dsymv | – | O(n^2) with per-element uplo branch and index swap and serial dot; restructure by columns; reduction order change alters bits. |
| `src/la/dsyr2.rs` | dsyr2 | – | Per-column triangle update a+=alpha*(x*y_j+y*x_j) over contiguous rows; slices vectorize; bit-identical. |
| `src/la/dtrevc.rs` | dtrevc | – | Back-substitution with axpy_col and per-row dots on column slices of T; O(n^3); axpy bit-safe, reductions not. |
| `src/la/dtrsm.rs` | dtrsm | – | solve_col row-wise dots with strided/closure access, gathers B into Vec per column; column-axpy form would vectorize but reorders sums. |
| `src/la/dtrtri.rs` | dtrtri | – | Inline dtrmv-style axpys a[(i,j)]+=t*a[(i,k)] over contiguous column (bit-safe), O(n^3), indexed so vectorization blocked. |
| `src/la/level1.rs` | ddot | – | Serial f64 sum over bounds-checked index; SIMD needs multiple accumulators, which reorders the reduction and changes bits vs Fortran. |
| `src/la/level1.rs` | daxpy | – | Indexed y[i]+=a*x[i] with bounds checks; slice form autovectorizes; elementwise so bit-identical (no FMA). |
| `src/la/level1.rs` | dscal | – | Indexed x[i]*=alpha with bounds checks; slice form vectorizes; bit-identical. |
| `src/la/level1.rs` | dswap | – | mem::swap through indexing; slice swap vectorizes; bit-identical. |
| `src/la/level2.rs` | dgemv | – | Trans::Yes column dot is serial reduction (no autovec; needs reassociation, changes bits). Trans::No axpy already vectorizes; also copies x. |
| `src/la/level2.rs` | dtrmv | – | Trans::Yes dot loops are serial reductions (reorder changes bits); no-trans axpy loops already autovectorize. |
| `src/la/zgetrf.rs` | zgetrf | – | Complex rank-1 trailing update (contiguous column) is O(n^3); complex multiply SIMD and bit-safe if same op order; indexed access blocks autovec. |

### VIA-LA (128)

| File | Routine | Rust/Fortran (n) | Reason |
|---|---|---|---|
| `src/a/ab01/ab01md.rs` | ab01md | 1.81 (128) | Hessenberg/QR via dgehrd, dlarf, dorgqr; own loops are copies/zeroing. Gains only if dlarf (serial dot, strided Right case) is SIMDed. |
| `src/a/ab01/ab01nd.rs` | ab01nd | 1.64 (128) | Staircase QR via mb03oy, dormqr, dorgqr, all built on dlarf; own loops are copies and zeroing. |
| `src/a/ab01/ab01od.rs` | ab01od | 1.79 (128) | dgerqf/dormrq reflector applications through dlarf; no own hot loops. |
| `src/a/ab08/ab08nd.rs` | ab08nd | 1.24 (128) | Reduction sweeps via dlarfg and dlatzm (serial dots, row-strided Right case); own loops are index shuffles. |
| `src/a/ab08/ab08nx.rs` | ab08nx | 1.03 (128) | Row-wise Householder/rank-revealing reduction using dlarf and dlatzm; only la kernels benefit. |
| `src/a/ab09/ab09ax.rs` | ab09ax | 0.12 (128) | Balancing truncation: per-column dtrmv/dgemv (serial dot in transposed forms) and dgeqrf/dlarf; dgemm/dtrmm already SIMD. |
| `src/a/ab09/ab09hy.rs` | ab09hy | 1.28 (128) | dgerqf/dormrq via dlarf and naive dtrsm (strided dot form); dgemm/dsyrk/dtrmm already SIMD. |
| `src/a/ab09/ab09ix.rs` | ab09ix | 0.27 (128) | Per-column dtrmv/dgemv (dot reduction serial), dgeqrf/dlarf; dgemm/dtrmm already SIMD. |
| `src/a/ab09/ab09jv.rs` | ab09jv | 0.03 (128) | Schur/Sylvester work via dgges (faer), dtrsyl/dtgsyl whose dot sums are scalar and strided; ratio far below 1 already. |
| `src/a/ab09/ab09jw.rs` | ab09jw | 1.48 (128) | dgges, dtgsyl and dtrsyl dominate; their scalar block-Sylvester dot sums are the only SIMD target. |
| `src/a/ab09/ab09kx.rs` | ab09kx | 1.21 (128) | dtrsyl (scalar strided dot sums per block) plus dgemm; own loops are reversal copies. |
| `src/a/ab13/ab13cd.rs` | ab13cd | 1.48 (64) | Hamiltonian bisection: dgees Schur sweeps, dpotrf/dpotrs, small dgemm; own loops O(n) or O(n^2) copies. |
| `src/a/ag08/ag08bd.rs` | ag08bd | 1.27 (64) | Row-wise RQ-style reduction via dlarfg/dlatzm Right (row-strided, serial dots); own loops are copies. |
| `src/d/de01/de01pd.rs` | de01pd | 1.48 (1024) | Cost is two dg01od Hartley transforms (scalar butterflies); own O(n) loop has dladiv. Benefits if dg01od is SIMDed. |
| `src/f/fb01/fb01qd.rs` | fb01qd | 1.60 (128) | dtrmm (faer) then mb04ld and dgelq2 reflectors through dlarf (Right case row-strided, serial dots). |
| `src/f/fb01/fb01rd.rs` | fb01rd | 1.23 (128) | dtrmm (faer) then mb04ld/dgelq2 reflector updates via dlarf (strided Right case). |
| `src/f/fb01/fb01sd.rs` | fb01sd | 0.65 (128) | dgeqrf/dormqr (dlarf), dtrmm and dgemm; own qz/sx row dots are O(n^2) strided and minor. |
| `src/f/fb01/fb01td.rs` | fb01td | 0.67 (128) | Per-column dtrmv, ddot and daxpy (scalar level-1 through ColRef indexing) plus mb04kd/mb04id reflectors. |
| `src/i/ib01/ib01md.rs` | ib01md | 0.70 (256) | Hankel build plus dgeqrf/dlarf QR path; syrk/gemm via faer matmul. col_axpy column loops are contiguous but bounds-checked. |
| `src/i/ib01/ib01my.rs` | ib01my | 1.22 (64) | Gram blocks via faer gemm, dgeqrf/dormqr/dlarf; hyperbolic row rotations are strided and sequential. |
| `src/i/ib01/ib01nd.rs` | ib01nd | 1.59 (64) | dgeqrf and six dormqr calls, all on dlarf; no own hot loops. |
| `src/i/ib01/ib01pd.rs` | ib01pd | 0.77 (256) | dgeqrf/dormqr via dlarf and naive row-dot dtrsm; dgemm already SIMD. |
| `src/i/ib01/ib01px.rs` | ib01px | 2.30 (64) | dgelsy reflector application plus mb01vd; own loops are O(n^2) negate/copy. |
| `src/i/ib01/ib01py.rs` | ib01py | 1.28 (64) | dgeqrf/dormqr via dlarf and naive dtrsm (strided row dots); no own hot loops. |
| `src/i/ib01/ib01qd.rs` | ib01qd | 0.05 (256) | dgeqrf/dormqr (dlarf) and dtrsm; dgelss uses faer SVD so already SIMD. |
| `src/i/ib01/ib01rd.rs` | ib01rd | 0.99 (256) | dgeqrf/dormqr (dlarf), dtrsv (strided row dots), dgelss via faer SVD. |
| `src/m/mb01/mb01td.rs` | mb01td | 0.63 (1024) | Per-column dtrmv plus daxpy on Hessenberg-structured product, O(n^3); dtrmv/daxpy kernels. |
| `src/m/mb02/mb02cd.rs` | mb02cd | 1.81 (128) | Block Toeplitz Cholesky/generator; cost in mb02cx/mb02cy -> dlarf, dormqr, dtrsm, dtrmm. |
| `src/m/mb02/mb02cu.rs` | mb02cu | 3.18 (128) | Generator reduction via dlarf/dgelq2 plus own column rot_below/hyp_below loops; dlarf Right is row-strided with serial dots. |
| `src/m/mb02/mb02cv.rs` | mb02cv | 1.21 (128) | Applies reflectors and hyperbolic rotations to generators; dlarf Right (row-strided serial dots), drot, hyp_rot. |
| `src/m/mb02/mb02cx.rs` | mb02cx | 1.24 (128) | dgeqrf/dlarf plus hyp_rot over row-strided vectors; per-column dependency chain. |
| `src/m/mb02/mb02cy.rs` | mb02cy | 0.02 (128) | dormqr/dlarf Left then hyp_rot on strided rows; dlarf serial dot dominates. |
| `src/m/mb02/mb02dd.rs` | mb02dd | 1.78 (128) | Block Toeplitz Cholesky/generator; cost in mb02cx/mb02cy -> dlarf, dormqr, dtrsm, dtrmm. |
| `src/m/mb02/mb02ed.rs` | mb02ed | 0.15 (128) | Block Toeplitz Cholesky/generator; cost in mb02cx/mb02cy -> dlarf, dormqr, dtrsm, dtrmm. |
| `src/m/mb02/mb02fd.rs` | mb02fd | 2.50 (128) | Block Toeplitz Cholesky/generator; cost in mb02cx/mb02cy -> dlarf, dormqr, dtrsm, dtrmm. |
| `src/m/mb02/mb02gd.rs` | mb02gd | 1.03 (128) | Block Toeplitz Cholesky/generator; cost in mb02cx/mb02cy -> dlarf, dormqr, dtrsm, dtrmm. |
| `src/m/mb02/mb02hd.rs` | mb02hd | 1.76 (128) | Block Toeplitz Cholesky/generator; cost in mb02cx/mb02cy -> dlarf, dormqr, dtrsm, dtrmm. |
| `src/m/mb02/mb02id.rs` | mb02id | 3.69 (128) | Block Toeplitz QR/least squares: dgeqrf/dorgqr (dlarf) and dtrsm; dense rebuild is O(n^2) copy. |
| `src/m/mb02/mb02jd.rs` | mb02jd | 3.79 (128) | Block Toeplitz QR/least squares: dgeqrf/dorgqr (dlarf) and dtrsm; dense rebuild is O(n^2) copy. |
| `src/m/mb02/mb02jx.rs` | mb02jx | 2.02 (64) | dgeqp3/dgeqrf/dorgqr (dlarf, dnrm2) and dtrmv power iterations; raw-pointer copy loops are O(n^2). |
| `src/m/mb02/mb02md.rs` | mb02md | 0.63 (256) | faer SVD then dgerqf/dormrq/dtrsm; la dlarf and scalar dtrsm. |
| `src/m/mb02/mb02nd.rs` | mb02nd | 1.14 (1024) | Total least squares via dgeqrf/dlarf Householder updates, dlartg chain and la dtrsm. |
| `src/m/mb02/mb02ny.rs` | mb02ny | 0.78 (1024) | Bidiagonal rotations applied to U,V via dlasr (bounds-checked, per-element pivot match); rotation chain generation is serial. |
| `src/m/mb02/mb02od.rs` | mb02od | 2.34 (1024) | Triangular solve/QR solve cost in la dtrsm (scalar per-column solve_col, serial dots) and dorm2r/dpotrf. |
| `src/m/mb02/mb02pd.rs` | mb02pd | 0.62 (256) | dgetrf plus dgerfs refinement; la dgetrf rank-1 update loop, dtrsm solves. |
| `src/m/mb02/mb02qd.rs` | mb02qd | 1.07 (256) | Triangular solve/QR solve cost in la dtrsm (scalar per-column solve_col, serial dots) and dorm2r/dpotrf. |
| `src/m/mb02/mb02qy.rs` | mb02qy | 0.38 (256) | Triangular solve/QR solve cost in la dtrsm (scalar per-column solve_col, serial dots) and dorm2r/dpotrf. |
| `src/m/mb02/mb02rd.rs` | mb02rd | 0.94 (1024) | Triangular solve/QR solve cost in la dtrsm (scalar per-column solve_col, serial dots) and dorm2r/dpotrf. |
| `src/m/mb02/mb02wd.rs` | mb02wd | 3.16 (256) | Conjugate gradient: per-iteration dsymv (scalar branchy matvec) dominates; own dot/nrm2/axpy are O(n) serial reductions. |
| `src/m/mb02/mb02xd.rs` | mb02xd | 0.91 (256) | Triangular solve/QR solve cost in la dtrsm (scalar per-column solve_col, serial dots) and dorm2r/dpotrf. |
| `src/m/mb03/mb03od.rs` | mb03od | 0.98 (256) | Rank-revealing QR: dgeqpf (dlarf, dnrm2) plus O(rank) incremental estimator. |
| `src/m/mb03/mb03oy.rs` | mb03oy | 0.88 (256) | Pivoted QR: dlarf Left, dnrm2 column norm downdates, dswap, idamax. |
| `src/m/mb03/mb03pd.rs` | mb03pd | 1.29 (256) | Pivoted RQ via mb04gd (dlarf Right, row dnrm2); estimator loop is O(rank^2). |
| `src/m/mb03/mb03py.rs` | mb03py | 1.53 (256) | Rank-revealing RQ: dlarf Right on rows (strided, serial dots) and row-wise norms. |
| `src/m/mb03/mb03vd.rs` | mb03vd | 3.74 (256) | Periodic Hessenberg reduction/generation: dlarfg plus dlarf/dorghr/dorgqr per matrix. |
| `src/m/mb03/mb03vy.rs` | mb03vy | 0.78 (256) | Periodic Hessenberg reduction/generation: dlarfg plus dlarf/dorghr/dorgqr per matrix. |
| `src/m/mb03/mb03wd.rs` | mb03wd | 2.50 (128) | Periodic QR bulge chase; dlarfx 2x2/3x3 reflectors applied across O(n) panels, serial chase order. |
| `src/m/mb04/mb04gd.rs` | mb04gd | 1.30 (256) | Householder QR/RQ/LQ applications; cost in dlarf (serial dot, row-strided Right), dgeqr2/dorm2r, dlasr, dsymv. |
| `src/m/mb04/mb04id.rs` | mb04id | 0.85 (256) | Householder QR/RQ/LQ applications; cost in dlarf (serial dot, row-strided Right), dgeqr2/dorm2r, dlasr, dsymv. |
| `src/m/mb04/mb04iy.rs` | mb04iy | 0.70 (256) | Householder QR/RQ/LQ applications; cost in dlarf (serial dot, row-strided Right), dgeqr2/dorm2r, dlasr, dsymv. |
| `src/m/mb04/mb04jd.rs` | mb04jd | 2.77 (256) | Householder QR/RQ/LQ applications; cost in dlarf (serial dot, row-strided Right), dgeqr2/dorm2r, dlasr, dsymv. |
| `src/m/mb04/mb04nd.rs` | mb04nd | 2.52 (256) | Householder application via mb04ny (kernel flagged YES-KERNEL there) plus dlarfg. |
| `src/m/mb04/mb04od.rs` | mb04od | 0.95 (256) | Householder application via mb04oy (kernel flagged YES-KERNEL there) plus dlarfg. |
| `src/m/mb04/mb04tt.rs` | mb04tt | 0.95 (1024) | Staircase reduction by drot_rows/drot_cols rotation sweeps; drot_cols contiguous, drot_rows strided. |
| `src/m/mb04/mb04tv.rs` | mb04tv | 0.90 (1024) | Staircase reduction by drot_rows/drot_cols rotation sweeps; drot_cols contiguous, drot_rows strided. |
| `src/m/mb04/mb04tw.rs` | mb04tw | 0.96 (1024) | Staircase reduction by drot_rows/drot_cols rotation sweeps; drot_cols contiguous, drot_rows strided. |
| `src/m/mb04/mb04ud.rs` | mb04ud | 2.81 (128) | Householder QR/RQ/LQ applications; cost in dlarf (serial dot, row-strided Right), dgeqr2/dorm2r, dlasr, dsymv. |
| `src/m/mb04/mb04xd.rs` | mb04xd | 1.77 (1024) | Householder QR/RQ/LQ applications; cost in dlarf (serial dot, row-strided Right), dgeqr2/dorm2r, dlasr, dsymv. |
| `src/m/mb04/mb04xy.rs` | mb04xy | 1.95 (1024) | Householder QR/RQ/LQ applications; cost in dlarf (serial dot, row-strided Right), dgeqr2/dorm2r, dlasr, dsymv. |
| `src/m/mb04/mb04zd.rs` | mb04zd | 1.83 (128) | Householder QR/RQ/LQ applications; cost in dlarf (serial dot, row-strided Right), dgeqr2/dorm2r, dlasr, dsymv. |
| `src/m/mb05/mb05md.rs` | mb05md | 2.82 (1024) | Matrix function via Schur/eigenvectors: la dtrsm (scalar solve_col), dtrmm, dgemm; dgehrd path via mb05my. |
| `src/m/mb05/mb05my.rs` | mb05my | 1.56 (64) | dgebal/dgehrd/dorghr/dtrevc: cost in dlarf (serial dot, row-strided Right) and dtrevc. |
| `src/m/mb05/mb05nd.rs` | mb05nd | 0.14 (128) | Pade exponential: dgesv (scalar dgetrf/dtrsm) dominates; scaling loops O(n^2). |
| `src/m/md03/md03bx.rs` | md03bx | 0.83 (512) | dgeqp3 plus dormqr (dlarf) QR of Jacobian; norm loops O(n^2). |
| `src/m/md03/md03by.rs` | md03by | 0.62 (1024) | Levenberg-Marquardt parameter: dtrsv, dtrmv, ddot, dnrm2 on triangular R. |
| `src/n/nf01/nf01ad.rs` | nf01ad | 1.16 (1024) | driver: tf01mx state propagation plus nf01ay; cost in nf01ay |
| `src/n/nf01/nf01bp.rs` | nf01bp | 1.03 (16) | Levenberg-Marquardt parameter loop of O(n) ddot/dnrm2/dtrmv/dgemv and nf01br/nf01bq calls |
| `src/n/nf01/nf01bq.rs` | nf01bq | 0.96 (1024) | triangular swaps O(n^2) strided plus mb04ow calls; dominated by mb04ow/nf01br |
| `src/n/nf01/nf01br.rs` | nf01br | 0.73 (1024) | block dtrsv/dgemv solves; strided swap helpers are O(n^2) one-off |
| `src/n/nf01/nf01bv.rs` | nf01bv | 0.26 (512) | Full: dsyrk (already SIMD). Packed: per-element serial column dots via indexed access, reorders FP if vectorized |
| `src/n/nf01/nf01bw.rs` | nf01bw | 0.85 (1024) | dgemv/dgemv-transpose per block; benefits from dgemv kernel SIMD (dot-form transpose is serial reduction) |
| `src/n/nf01/nf01bx.rs` | nf01bx | 0.86 (1024) | two dgemv calls (J x then J^T w); dgemv transpose dot reduction not vectorized |
| `src/s/sb01/sb01bd.rs` | sb01bd | 0.88 (1024) | real-Schur pole shift driven by dgees/drot_rows/drot_cols/dgemm; cost in drot kernels |
| `src/s/sb02/sb02mu.rs` | sb02mu | 11.79 (128) | cost in dgetrf/dgetrs/dgemm (11.8x ratio is LU, not own loops) |
| `src/s/sb02/sb02nd.rs` | sb02nd | 0.48 (128) | dpotrf/dgeqrf/dlange driven; own loops are O(m^2) triangle copies |
| `src/s/sb04/sb04md.rs` | sb04md | 1.29 (64) | driver around dgees/dtrsyl solvers and gemm; no own hot loop |
| `src/s/sb04/sb04nd.rs` | sb04nd | 1.36 (512) | driver around dgees/dtrsyl solvers and gemm; no own hot loop |
| `src/s/sb04/sb04nv.rs` | sb04nv | 0.55 (1024) | just dgemv calls on blocks; benefits only from dgemv kernel SIMD |
| `src/s/sb04/sb04nw.rs` | sb04nw | 0.39 (1024) | just dgemv calls on blocks; benefits only from dgemv kernel SIMD |
| `src/s/sb04/sb04pd.rs` | sb04pd | 0.77 (64) | driver around dgees/dtrsyl solvers and gemm; no own hot loop |
| `src/s/sb04/sb04qd.rs` | sb04qd | 0.98 (64) | driver around dgees/dtrsyl solvers and gemm; no own hot loop |
| `src/s/sb04/sb04rd.rs` | sb04rd | 1.01 (64) | driver around dgees/dtrsyl solvers and gemm; no own hot loop |
| `src/s/sb08/sb08dd.rs` | sb08dd | 1.62 (16) | drot_rows/drot_cols and dtrmv/dgemm calls dominate |
| `src/s/sb08/sb08fd.rs` | sb08fd | 1.69 (16) | drot_rows/drot_cols calls dominate |
| `src/s/sg03/sg03ad.rs` | sg03ad | 0.54 (256) | driver calling dnrm2 on column norms; cost in faer decomposition/solvers |
| `src/t/tb01/tb01md.rs` | TB01MD | 2.61 (128) | Householder reduction; cost is apply_split to dlatzm (dgemv/ger-like) on A and U; dlarfg O(n). |
| `src/t/tb01/tb01nd.rs` | TB01ND | 1.97 (128) | Same as tb01md: dlarfg plus dlatzm reflector applications to A, C and U dominate; benefits from dgemv/dger SIMD. |
| `src/t/tb01/tb01ud.rs` | TB01UD | 1.83 (128) | Controllability staircase: dormqr/dlarf applications and mb03oy; copies are O(n^2) memcpy-like; dormqr kernels dominate. |
| `src/t/tb01/tb01zd.rs` | TB01ZD | 1.76 (128) | Householder reduction via dlarf (left/right reflectors) and dgehrd; cost is dgemv/dger inside dlarf. |
| `src/t/tg01/tg01cd.rs` | TG01CD | 1.85 (256) | dgeqrf plus dormqr on A, B, Q; cost in dlarf-based reflector application (dgemv/ger kernels). |
| `src/t/tg01/tg01dd.rs` | TG01DD | 3.88 (256) | dgerqf plus dormrq on A, C, Z; dominated by reflector application (dgemv/ger kernels); ratio 3.9. |
| `src/t/tg01/tg01fd.rs` | TG01FD | 1.13 (128) | mb03oy rank-revealing RQ, dormqr, dlatzm reflector applications; dominated by reflector kernels (dgemv/ger). |
| `src/t/tg01/tg01hx.rs` | TG01HX | 0.80 (128) | Staircase via dlarfg/dlatzm reflectors plus drot/dswap Givens (level1); level1 kernels bounds-checked, sequential rotation chain. |
| `src/la/dgebrd.rs` | dgebrd | – | Cost is dlarf and dlarfg calls per step. |
| `src/la/dgehrd.rs` | dgehrd | – | Cost is dlarf Left and Right applications. |
| `src/la/dgelq2.rs` | dgelq2 | – | Cost is dlarf Right and dlarfg per row. |
| `src/la/dgelsy.rs` | dgelsy | – | Own apply_reflector dot/axpy loops (like dlarf) plus faer triangular solves and QR; same dlarf-style kernel. |
| `src/la/dgeqlf.rs` | dgeqlf | – | Cost is dlarf Left and dlarfg per column. |
| `src/la/dgeqpf.rs` | dgeqpf | – | Uses dlarf, dnrm2, dswap, idamax; dominant cost is dlarf. |
| `src/la/dgeqr2.rs` | dgeqr2 | – | Cost is dlarf Left and dlarfg per column. |
| `src/la/dgeqrf.rs` | dgeqrf | – | Unblocked loop of dlarf Left and dlarfg; blocking would help more than SIMD. |
| `src/la/dgerq2.rs` | dgerq2 | – | Cost is dlarf Right and dlarfg per row. |
| `src/la/dgerqf.rs` | dgerqf | – | Cost is dlarf Right and dlarfg per row. |
| `src/la/dgetri.rs` | dgetri | – | Calls dtrtri and dgemv-like updates; cost dominated by those kernels. |
| `src/la/dlaic1.rs` | dlaic1 | – | O(n) ddot of x and w plus scalar math; benefits only if ddot SIMDed (reorders bits). |
| `src/la/dlarfg.rs` | dlarfg | – | norm_l2 and scal over column are faer calls (already SIMD); rest O(1). |
| `src/la/dorghr.rs` | dorghr | – | Shift copy then dorgqr; cost is dorgqr dlarf calls. |
| `src/la/dorgqr.rs` | dorgqr | – | Cost is dlarf Left per reflector. |
| `src/la/dorm2r.rs` | dorm2r | – | Cost is dlarf per reflector. |
| `src/la/dormhr.rs` | dormhr | – | Cost is dlarf per reflector. |
| `src/la/dorml2.rs` | dorml2 | – | Cost is dlarf per reflector. |
| `src/la/dormql.rs` | dormql | – | Cost is dlarf per reflector. |
| `src/la/dormqr.rs` | dormqr | – | Cost is dlarf per reflector. |
| `src/la/dormr2.rs` | dormr2 | – | Cost is dlarf per reflector. |
| `src/la/dormrq.rs` | dormrq | – | Cost is dlarf per reflector. |
| `src/la/dormrz.rs` | dormrz | – | Cost is dlarz-style reflector applications. |
| `src/la/dtrcon.rs` | dtrcon | – | Estimator calls dtrsv repeatedly, plus faer triangular solves for dpocon; benefits from dtrsv. |
| `src/la/dtzrzf.rs` | dtzrzf | – | Calls dlarfg and dlarz-style applications per row. |

### ALREADY (99)

| File | Routine | Rust/Fortran (n) | Reason |
|---|---|---|---|
| `src/a/ab04/ab04md.rs` | ab04md | 0.17 (512) | faer partial-pivot LU, solve and matmul; remaining O(n^2) scaling loop is contiguous and autovectorizes. |
| `src/a/ab05/ab05md.rs` | ab05md | 0.16 (1024) | Four faer matmul calls build the cascade blocks; no scalar kernels. |
| `src/a/ab05/ab05nd.rs` | ab05nd | 0.15 (1024) | faer LU solve and matmul only; no scalar inner loops. |
| `src/a/ab05/ab05rd.rs` | ab05rd | 0.19 (1024) | Six dgemm calls over faer matmul; already SIMD. |
| `src/a/ab05/ab05sd.rs` | ab05sd | 0.29 (1024) | dgemm (faer) dominates; dgetrf/dgetrs/dgecon operate on small p x p blocks. |
| `src/a/ab07/ab07nd.rs` | ab07nd | 0.12 (1024) | dgemm (faer) plus dgetrf/dgetri on m x m; matmul dominates and is already SIMD. |
| `src/a/ab09/ab09bx.rs` | ab09bx | 0.60 (128) | dtrmm (faer) dominates; column scaling loop over contiguous columns autovectorizes. |
| `src/a/ab09/ab09dd.rs` | ab09dd | 0.20 (1024) | dgemm (faer) dominates; dgetrf/dgetrs on small blocks; no own kernels. |
| `src/a/ab09/ab09iy.rs` | ab09iy | 1.20 (128) | dgemm/dsyev dominate; own loops are O(n^2) triangular copies and column scalings. |
| `src/a/ab13/ab13bd.rs` | ab13bd | 1.56 (16) | dtrmm, dlange and Schur/norm via faer; no own hot loops. |
| `src/a/ab13/ab13dd.rs` | ab13dd | 1.13 (64) | faer eigenvalues/SVD, dgges and gain evaluations; own loops are O(n) or O(n^2) assembly. |
| `src/a/ab13/ab13ed.rs` | ab13ed | 1.76 (64) | Hamiltonian-square eigenvalues via faer/dgees; own loops are O(n) or O(n^2) assembly. |
| `src/a/ab13/ab13fd.rs` | ab13fd | 1.74 (64) | ham_sq_eigs via faer eigenvalues; own scan loops are O(n) and branchy. |
| `src/d/de01/de01od.rs` | de01od | 0.91 (1024) | Cost is two dg01md FFTs (already vectorized); mirrored O(n) post-processing loop with dladiv is scalar. |
| `src/d/dg01/dg01md.rs` | dg01md | 1.06 (1024) | Butterfly loop already reordered to contiguous twiddle arrays and vectorizes; bit-reverse and recurrence are O(n). |
| `src/d/dg01/dg01nd.rs` | dg01nd | 1.01 (1024) | Wrapper over dg01md (already vectorized) plus O(n) dg01ny. |
| `src/f/fb01/fb01vd.rs` | fb01vd | 0.15 (128) | faer matmul and triangular solves with dpotrf on l x l; no scalar kernels. |
| `src/i/ib01/ib01cd.rs` | ib01cd | 0.52 (256) | faer matmul and Schur via tb01wd; O(n^2) copies only. |
| `src/m/ma02.rs` | ma02dd_pack | 1.04 (1024) | Contiguous column segment copy into packed array; memcpy-like. |
| `src/m/ma02.rs` | ma02dd_unpack | 1.05 (1024) | Contiguous column segment copy from packed array; memcpy-like. |
| `src/m/mb01/mb01rd.rs` | mb01rd | 0.21 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01ru.rs` | mb01ru | 0.36 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01rw.rs` | mb01rw | 0.16 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01rx.rs` | mb01rx | 0.29 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01ry.rs` | mb01ry | 0.39 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01ud.rs` | mb01ud | 0.25 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01uw.rs` | mb01uw | 0.25 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01wd.rs` | mb01wd | 0.21 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01xd.rs` | mb01xd | 0.99 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01xy.rs` | mb01xy | 1.09 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01yd.rs` | mb01yd | 1.76 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb01/mb01zd.rs` | mb01zd | 0.56 (1024) | Built on faer dgemm/dsyrk/dtrmm wrappers; only O(n^2) triangle copies outside. |
| `src/m/mb02/mb02kd.rs` | mb02kd | 5.43 (256) | Block Toeplitz product via faer matmul per block. |
| `src/m/mb02/mb02ud.rs` | mb02ud | 0.26 (128) | Dense products via faer dgemm. |
| `src/m/mb03/mb03ny.rs` | mb03ny | 0.80 (128) | SVD via faer. |
| `src/m/mb03/mb03sd.rs` | mb03sd | 0.38 (128) | Eigenvalues via faer; remaining loops O(n^2) control. |
| `src/m/mb03/mb03ud.rs` | mb03ud | 0.43 (256) | SVD via faer; O(n^2) copies. |
| `src/m/mc03/mc03nd.rs` | mc03nd | 1.77 (32) | Block work via faer dgemm; remaining loops are small structure copies. |
| `src/m/mc03/mc03ny.rs` | mc03ny | 0.68 (128) | Block work via faer dgemm; remaining loops are small structure copies. |
| `src/n/nf01/nf01bs.rs` | nf01bs | 0.90 (256) | dgeqp3/dormqr (faer) per block; O(n^2) copies and prefix dots are minor |
| `src/n/nf01/nf01bu.rs` | nf01bu | 0.23 (512) | builds dense J then nf01bv dsyrk; only O(mn) fill |
| `src/s/sb02/sb02md.rs` | sb02md | 1.65 (128) | dominated by faer/la gemm, LU, dgees calls; O(n^2) copies or scaling loops autovectorize |
| `src/s/sb02/sb02od.rs` | sb02od | 1.66 (64) | dominated by faer/la gemm, LU, dgees calls; O(n^2) copies or scaling loops autovectorize |
| `src/s/sb02/sb02pd.rs` | sb02pd | 1.47 (24) | dominated by faer/la gemm, LU, dgees calls; O(n^2) copies or scaling loops autovectorize |
| `src/s/sb02/sb02qd.rs` | sb02qd | 0.78 (48) | dominated by faer/la gemm, LU, dgees calls; O(n^2) copies or scaling loops autovectorize |
| `src/s/sb02/sb02rd.rs` | sb02rd | 1.34 (24) | dominated by faer/la gemm, LU, dgees calls; O(n^2) copies or scaling loops autovectorize |
| `src/s/sb02/sb02ru.rs` | sb02ru | 0.77 (128) | dominated by faer/la gemm, LU, dgees calls; O(n^2) copies or scaling loops autovectorize |
| `src/s/sb02/sb02sd.rs` | sb02sd | 0.83 (48) | dominated by faer/la gemm, LU, dgees calls; O(n^2) copies or scaling loops autovectorize |
| `src/s/sb03/sb03md.rs` | sb03md | 1.47 (64) | faer dgees/gemm/syr2k dominated; elementwise O(n^2) loops over contiguous columns |
| `src/s/sb03/sb03qd.rs` | sb03qd | 0.76 (64) | faer dgees/gemm/syr2k dominated; elementwise O(n^2) loops over contiguous columns |
| `src/s/sb03/sb03qx.rs` | sb03qx | 1.08 (1024) | faer dgees/gemm/syr2k dominated; elementwise O(n^2) loops over contiguous columns |
| `src/s/sb03/sb03qy.rs` | sb03qy | 0.48 (1024) | faer dgees/gemm/syr2k dominated; elementwise O(n^2) loops over contiguous columns |
| `src/s/sb03/sb03rd.rs` | sb03rd | 1.57 (256) | faer dgees/gemm/syr2k dominated; elementwise O(n^2) loops over contiguous columns |
| `src/s/sb03/sb03sd.rs` | sb03sd | 0.96 (64) | faer dgees/gemm/syr2k dominated; elementwise O(n^2) loops over contiguous columns |
| `src/s/sb03/sb03td.rs` | sb03td | 0.60 (64) | faer dgees/gemm/syr2k dominated; elementwise O(n^2) loops over contiguous columns |
| `src/s/sb08/sb08gd.rs` | sb08gd | 0.21 (1024) | dgetrf/dgetrs/dgemm via faer |
| `src/s/sb08/sb08hd.rs` | sb08hd | 0.32 (1024) | dtrsm/dgetrf/dgemm via faer |
| `src/s/sb10/sb10dd.rs` | sb10dd | 1.28 (1024) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10ed.rs` | sb10ed | – | faer dgemm/dsyrk/dtrsm/dpotrf/dgees dominated |
| `src/s/sb10/sb10id.rs` | sb10id | – | faer dgemm/dsyrk dominated |
| `src/s/sb10/sb10jd.rs` | sb10jd | 0.24 (128) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10kd.rs` | sb10kd | 0.86 (256) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10ld.rs` | sb10ld | 4.17 (256) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10pd.rs` | sb10pd | 1.38 (128) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10qd.rs` | sb10qd | – | faer matmul dominated; small triangle copy loops |
| `src/s/sb10/sb10rd.rs` | sb10rd | 0.22 (256) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10sd.rs` | sb10sd | 1.37 (1024) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10td.rs` | sb10td | 0.09 (256) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10ud.rs` | sb10ud | 0.08 (256) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10vd.rs` | sb10vd | – | faer matmul dominated; O(nm) subtraction loops contiguous, autovectorize |
| `src/s/sb10/sb10wd.rs` | sb10wd | 2.37 (1024) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10zd.rs` | sb10zd | 0.58 (256) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb10/sb10zp.rs` | sb10zp | 1.95 (1024) | cost dominated by faer dgemm/dsyrk/dtrsm/factorizations or O(n^2) scaling loops; already SIMD |
| `src/s/sb16/sb16ay.rs` | sb16ay | – | faer gemm/Lyapunov solves; O(n^2) triangle scaling/copy loops contiguous |
| `src/s/sb16/sb16cy.rs` | sb16cy | – | faer decomposition/gemm calls dominate |
| `src/s/sg02/sg02ad.rs` | sg02ad | 1.08 (128) | faer QZ/gemm dominated; O(n^2) copy loops |
| `src/t/tb01/tb01kd.rs` | TB01KD | 1.46 (1024) | Delegates to tb01ld, dtrsyl and three dgemm calls (faer matmul); remaining zeroing loop trivial. |
| `src/t/tb01/tb01ld.rs` | TB01LD | 2.72 (1024) | Schur reorder in mb03qd (Givens, sequential) plus two faer matmul transforms of B and C. |
| `src/t/tb01/tb01wd.rs` | TB01WD | 1.11 (128) | dgees (Schur) plus two faer matmul products; nothing else. |
| `src/t/tb03/tb03ay.rs` | TB03AY | 1.38 (128) | Block dgemm (faer) and dtrsm; elementwise subtract loops are small contiguous column loops that autovectorize. |
| `src/t/tb04/tb04bv.rs` | TB04BV | 0.13 (1024) | Polynomial gn[t] -= dij*gd[t] contiguous axpy loops autovectorize; remaining logic scalar per entry; Rust already faster. |
| `src/t/tb04/tb04bw.rs` | TB04BW | 0.29 (1024) | Contiguous slice axpy gn += dij*gd autovectorizes; rest is O(1) per entry; Rust 3x faster than Fortran. |
| `src/t/tf01/tf01md.rs` | TF01MD | 0.25 (256) | Per-step faer matmul matrix-vector products (state update); inherently sequential across steps. |
| `src/t/tf01/tf01mx.rs` | TF01MX | 0.32 (256) | Per-step faer matmul of the (n+p)x(n+m) system matrix with a vector; sequential across steps. |
| `src/t/tf01/tf01my.rs` | TF01MY | 0.52 (256) | Per-step dgemv No-transpose (column axpy form, autovectorizes) and final dgemm; sequential across steps. |
| `src/t/tf01/tf01nd.rs` | TF01ND | 0.99 (256) | dgemv No-trans and dgemm vectorize; banded Hessenberg row dot is <=3 terms, strided; not worth SIMD. |
| `src/t/tf01/tf01rd.rs` | TF01RD | 0.10 (256) | Repeated faer dgemm (C*A^k*B) and ca = ca*a via faer; already SIMD. |
| `src/t/tg01/tg01ed.rs` | TG01ED | 0.27 (128) | Two SVDs (faer) and faer matrix products q^T*a*z; no own hot loop. |
| `src/t/tg01/tg01wd.rs` | TG01WD | 0.58 (128) | dgges (QZ) plus two faer matrix products for B and C updates. |
| `src/la/dgeev.rs` | dgeev_eig | – | Delegates to faer eigen decomposition after balancing and Hessenberg; faer SIMD. |
| `src/la/dgelss.rs` | dgelss | – | faer SVD does the heavy work; remaining solve loops O(mn*nrhs) small. |
| `src/la/dgesvd.rs` | dgesvd | – | Wraps faer SVD, already SIMD. |
| `src/la/dgges.rs` | dgges | – | faer generalized Hessenberg, QZ and QR do the work. |
| `src/la/dsyev.rs` | dsyev | – | Wraps faer self-adjoint eigendecomposition. |
| `src/la/level1.rs` | dcopy | – | faer copy_from, memcpy-like. |
| `src/la/level3.rs` | dgemm | – | faer matmul (SIMD); only the beta scale loop is scalar. |
| `src/la/level3.rs` | dtrmm | – | Dense faer matmul on materialized triangle; extra copies are memory-bound, not SIMD-limited. |
| `src/la/level3.rs` | dsyrk | – | faer matmul into temp; update_triangle is O(n^2) and minor. |
| `src/la/level3.rs` | dsyr2k | – | Two faer matmuls into temp; update_triangle minor. |

### NO (219)

| File | Routine | Rust/Fortran (n) | Reason |
|---|---|---|---|
| `src/a/ab05/ab05od.rs` | ab05od | 0.93 (1024) | Pure block copies/assembly of output matrices; memory-bound, no arithmetic kernel. |
| `src/a/ab05/ab05pd.rs` | ab05pd | 0.95 (1024) | Block assembly (copy/add of A,B,C,D blocks); memory-bound O(n^2). |
| `src/a/ab05/ab05qd.rs` | ab05qd | 0.98 (1024) | Block assembly of the output matrices; memory-bound O(n^2), no hot arithmetic loop. |
| `src/a/ab07/ab07md.rs` | ab07md | 1.90 (1024) | In-place transpose swap loop is strided and memory-bound; SIMD does not help. |
| `src/a/ab08/ab08md.rs` | ab08md | 1.15 (128) | Thin wrapper delegating to ab08nx; no loops of its own. |
| `src/a/ab09/ab09jx.rs` | ab09jx | 1.20 (1024) | O(n) eigenvalue domain check with branches; no hot loop. |
| `src/a/ab13/ab13ax.rs` | ab13ax | 3.70 (16) | Dominated by sb03ou Lyapunov solves and mb03ud SVD; own triangular axpy loop is O(n^3/6) at tiny n. |
| `src/a/ab13/ab13dx.rs` | ab13dx | 0.36 (64) | Hessenberg complex LU (O(n^2), sequential) plus faer SVD; no vectorizable own loop. |
| `src/a/ag07/ag07bd.rs` | ag07bd | 0.73 (1024) | Block assembly of descriptor-system inverse; copies only. |
| `src/a/ag08/ag08by.rs` | ag08by | 0.94 (64) | Givens chains (dlartg, drot_cols), column pivot search and norm downdating; sequential dependencies. |
| `src/b/bb01/bb01ad.rs` | bb01ad | 0.00 (1) | Benchmark example generator: parsing and filling fixed example matrices; data-generation dominated. |
| `src/b/bb02/bb02ad.rs` | bb02ad | 0.00 (1) | Benchmark example generator: file parsing and element fills; no hot arithmetic loop. |
| `src/b/bb03/bb03ad.rs` | bb03ad | 0.05 (128) | Example generator filling matrices elementwise with powi; O(n^2) data generation. |
| `src/b/bb04/bb04ad.rs` | bb04ad | 0.04 (128) | Example generator for Lyapunov/Stein benchmarks; O(n^2) element fills with powi. |
| `src/b/bd01/bd01ad.rs` | bd01ad | 0.00 (1) | Example generator for descriptor systems; element fills and parsing, O(n^2). |
| `src/b/bd02/bd02ad.rs` | bd02ad | 0.00 (1) | Example generator for discrete-time systems; element fills, O(n^2). |
| `src/d/df01/df01md.rs` | df01md | 1.18 (1024) | O(n) loops with one libm sin per output element; vector sin would change bits. FFT part is dg01nd/dg01md. |
| `src/d/dg01/dg01ny.rs` | dg01ny | 1.12 (1024) | O(n) twiddle recurrence with reversed index pairing; serial dependency, tiny cost next to the FFT. |
| `src/d/dk01/dk01md.rs` | dk01md | 1.35 (1024) | O(n) window with one libm cos per element; vector cos would change bits. |
| `src/f/fd01/fd01ad.rs` | fd01ad | 0.74 (1024) | Givens (dlartg) recurrences along the filter order; sequential dependencies, O(L) per call. |
| `src/i/ib01/ib01ad.rs` | ib01ad | 0.95 (256) | Driver chaining ib01md/ib01nd/ib01od; no loops of its own. |
| `src/i/ib01/ib01od.rs` | ib01od | 0.00 (1) | O(n) singular-value gap/threshold scan with log10; no hot loop. |
| `src/i/ib01/ib01oy.rs` | ib01oy | 0.03 (1) | Interactive order confirmation with console I/O; no computation. |
| `src/m/ma01.rs` | ma01 | – | Scalar complex square root; O(1). |
| `src/m/ma02.rs` | ma02ad | 1.07 (1024) | Triangle transpose copy; strided, memory-bound. |
| `src/m/ma02.rs` | ma02bd | 0.96 (1024) | Row/column reversal swaps; strided permutation. |
| `src/m/ma02.rs` | ma02cd | 1.03 (1024) | Pertranspose swaps along diagonals; strided. |
| `src/m/ma02.rs` | ma02ed | 1.01 (1024) | Triangle symmetrize copy a[j,i]=a[i,j]; strided transpose. |
| `src/m/ma02.rs` | ma02fd | 0.28 (1) | Scalar hyperbolic rotation setup; O(1). |
| `src/m/mb01/mb01pd.rs` | mb01pd | 0.93 (1024) | Scaling decision and error checks; delegates to mb01qd. |
| `src/m/mb01/mb01qd.rs` | mb01qd | 0.91 (1024) | Rare out-of-range scaling pass; memory-bound O(mn) elementwise multiply with per-column row-range computation. |
| `src/m/mb02/mb02rz.rs` | mb02rz | 0.98 (1024) | Complex c64 Hessenberg LU solve/estimate; strided row-wise serial dots and recurrences. |
| `src/m/mb02/mb02sd.rs` | mb02sd | 0.90 (1024) | Hessenberg LU: O(n) row operations on strided rows (row j, j+1 across columns); O(n^2) total. |
| `src/m/mb02/mb02sz.rs` | mb02sz | 1.49 (1024) | Complex c64 Hessenberg LU solve/estimate; strided row-wise serial dots and recurrences. |
| `src/m/mb02/mb02td.rs` | mb02td | 1.02 (1024) | Condition estimate: O(n^2) serial triangular recurrences with row-strided dots. |
| `src/m/mb02/mb02tz.rs` | mb02tz | 0.92 (1024) | Complex c64 Hessenberg LU solve/estimate; strided row-wise serial dots and recurrences. |
| `src/m/mb02/mb02uu.rs` | mb02uu | 1.00 (1024) | Small O(n^2) LU-solve; back-substitution is serial strided dot, forward is short axpy. |
| `src/m/mb03/mb03md.rs` | mb03md | 1.54 (1024) | Sturm/bisection recurrence with divisions; sequential O(n) per step. |
| `src/m/mb03/mb03my.rs` | mb03my | 0.97 (1024) | O(n) min-abs scan. |
| `src/m/mb03/mb03nd.rs` | mb03nd | 1.65 (1024) | Sturm/bisection recurrence with divisions; sequential O(n) per step. |
| `src/m/mb03/mb03qd.rs` | mb03qd | 0.76 (256) | Eigenvalue block reordering/extraction control logic; Givens/swap sequences, little contiguous work. |
| `src/m/mb03/mb03qx.rs` | mb03qx | 0.45 (1024) | Eigenvalue block reordering/extraction control logic; Givens/swap sequences, little contiguous work. |
| `src/m/mb03/mb03qy.rs` | mb03qy | 0.82 (1024) | Single 2x2 block standardization; O(n) rotations on rows/columns. |
| `src/m/mb03/mb03rd.rs` | mb03rd | 0.86 (128) | Eigenvalue block reordering/extraction control logic; Givens/swap sequences, little contiguous work. |
| `src/m/mb03/mb03rx.rs` | mb03rx | 1.78 (128) | Eigenvalue block reordering/extraction control logic; Givens/swap sequences, little contiguous work. |
| `src/m/mb03/mb03ry.rs` | mb03ry | 0.92 (256) | Block Sylvester substitution with 1x1/2x2 blocks; short strided serial dots, faer matmul for the bulk. |
| `src/m/mb03/mb03wx.rs` | mb03wx | 0.00 (1024) | Eigenvalue block reordering/extraction control logic; Givens/swap sequences, little contiguous work. |
| `src/m/mb04/mb04dy.rs` | mb04dy | 0.99 (1024) | Balancing: row/column abs-sum scans (strided) and sequential scaling decisions; O(n^2) per sweep. |
| `src/m/mb04/mb04md.rs` | mb04md | 1.01 (1024) | Balancing: row/column abs-sum scans (strided) and sequential scaling decisions; O(n^2) per sweep. |
| `src/m/mb04/mb04ow.rs` | mb04ow | 0.95 (1024) | Givens chain with drot on row-strided matrix rows; sequential dependency, O(n^2) total. |
| `src/m/mb04/mb04ox.rs` | mb04ox | 1.05 (1024) | Givens chain with drot on row-strided matrix rows; sequential dependency, O(n^2) total. |
| `src/m/mb04/mb04tx.rs` | mb04tx | 0.81 (64) | Staircase/Kronecker-form control logic with short rotation chains; Givens sequence dependent. |
| `src/m/mb04/mb04ty.rs` | mb04ty | 0.99 (1024) | Staircase/Kronecker-form control logic with short rotation chains; Givens sequence dependent. |
| `src/m/mb04/mb04vd.rs` | mb04vd | 1.02 (64) | Staircase/Kronecker-form control logic with short rotation chains; Givens sequence dependent. |
| `src/m/mb04/mb04vx.rs` | mb04vx | 1.02 (1024) | Staircase/Kronecker-form control logic with short rotation chains; Givens sequence dependent. |
| `src/m/mb04/mb04yw.rs` | mb04yw | 1.23 (1024) | Implicit zero-shift QR sweep on d,e: dlartg recurrence, strictly sequential O(n). |
| `src/m/mb05/mb05oy.rs` | mb05oy | 1.02 (1024) | Balancing back-transform: O(n^2) row/column scaling and permutation swaps; memory-bound. |
| `src/m/mc01/mc01md.rs` | mc01md | 2.17 (1024) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01nd.rs` | mc01nd | 1.09 (1024) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01od.rs` | mc01od | 0.90 (1024) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01pd.rs` | mc01pd | 0.92 (1024) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01py.rs` | mc01py | 1.12 (1024) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01qd.rs` | mc01qd | 0.89 (1024) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01sd.rs` | mc01sd | 0.26 (1024) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01sw.rs` | mc01sw | 0.84 (1) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01sx.rs` | mc01sx | 1.90 (1024) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01sy.rs` | mc01sy | 0.07 (1) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01td.rs` | mc01td | 1.63 (1024) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01vd.rs` | mc01vd | 0.42 (1) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc01/mc01wd.rs` | mc01wd | 1.05 (1024) | Polynomial recurrence (Horner, synthetic division, Routh, scaling): sequential dependencies, O(n) to O(n^2), small. |
| `src/m/mc03/mc03nx.rs` | mc03nx | 20.25 (256) | Builds pencil via from_fn and element copies (data generation); 20x ratio is construction overhead, not arithmetic. |
| `src/m/md03/md03ad.rs` | md03ad | 1.48 (1) | Levenberg-Marquardt driver dominated by user callbacks/QR calls; O(n) vector ops. |
| `src/m/md03/md03ba.rs` | md03ba | 0.81 (512) | Thin wrappers around md03bx/lmpar; no inner kernel. |
| `src/m/md03/md03bb.rs` | md03bb | 0.70 (1024) | Thin wrappers around md03bx/lmpar; no inner kernel. |
| `src/m/md03/md03bd.rs` | md03bd | 1.88 (1) | Levenberg-Marquardt driver dominated by user callbacks/QR calls; O(n) vector ops. |
| `src/m/md03/md03bf.rs` | md03bf | 0.54 (1) | Fixed 15-point test function/Jacobian data generation. |
| `src/n/nf01/nf01ba.rs` | nf01ba | 0.97 (1024) | dispatch wrapper plus O(nsmp) error and norm sums |
| `src/n/nf01/nf01bb.rs` | nf01bb | 1.33 (64) | dispatch wrapper; O(nsmp*l) error subtraction |
| `src/n/nf01/nf01be.rs` | nf01be | 0.89 (1024) | dispatch wrapper over nf01b_common |
| `src/n/nf01/nf01bf.rs` | nf01bf | 1.06 (64) | dispatch wrapper over nf01b_wiener |
| `src/s/sb01/sb01bx.rs` | sb01bx | 1.04 (1024) | O(n) or Householder/rotation chains on tiny blocks; sequential, below SIMD break-even |
| `src/s/sb01/sb01by.rs` | sb01by | 0.98 (1) | O(n) or Householder/rotation chains on tiny blocks; sequential, below SIMD break-even |
| `src/s/sb01/sb01dd.rs` | sb01dd | 1.69 (1024) | pole-placement recurrence with dlarf on small blocks; sequential, O(n) vector ops |
| `src/s/sb01/sb01fy.rs` | sb01fy | 0.89 (1) | O(n) or Householder/rotation chains on tiny blocks; sequential, below SIMD break-even |
| `src/s/sb01/sb01md.rs` | sb01md | 0.89 (16) | pole-placement recurrences on O(n) vectors; sequential dependence |
| `src/s/sb02/sb02cx.rs` | sb02cx | 0.33 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb02/sb02mr.rs` | sb02mr | 0.73 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb02/sb02ms.rs` | sb02ms | 0.19 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb02/sb02mv.rs` | sb02mv | 0.68 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb02/sb02mw.rs` | sb02mw | 0.22 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb02/sb02ou.rs` | sb02ou | 0.67 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb02/sb02ov.rs` | sb02ov | 0.22 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb02/sb02ow.rs` | sb02ow | 0.69 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb02/sb02ox.rs` | sb02ox | 0.22 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb03/sb03mu.rs` | sb03mu | 1.38 (1) | fixed 2x2/4x4 or 4x4/16x16 dense solve with scalar scaling checks; tiny sizes, sequential |
| `src/s/sb03/sb03mv.rs` | sb03mv | 1.13 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb03/sb03mw.rs` | sb03mw | 1.18 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb03/sb03mx.rs` | sb03mx | 2.11 (128) | 1x1/2x2 block Sylvester solves via dlaln2 style kernels; strided, small blocks |
| `src/s/sb03/sb03my.rs` | sb03my | 1.67 (128) | blocked quasi-triangular solve with 1x1/2x2 blocks; strided row accesses, tiny kb/lb, serial dot sums |
| `src/s/sb03/sb03od.rs` | sb03od | 1.38 (64) | triangular copies/scaling plus dgerqf; O(n^2) strided or one-off copying |
| `src/s/sb03/sb03or.rs` | sb03or | 1.55 (1024) | 1x1/2x2 block back-substitution; row-strided dots and tiny blocks |
| `src/s/sb03/sb03ot.rs` | sb03ot | 2.92 (64) | blocked Cholesky factor solve with 1x1/2x2 blocks, strided row accesses ss!(k,k+1+j), dtrmv/dlarfg calls; ratio 2.9 but control/stride bound |
| `src/s/sb03/sb03ou.rs` | sb03ou | 3.14 (64) | triangular copies/scaling plus dgerqf; O(n^2) strided or one-off copying |
| `src/s/sb03/sb03ov.rs` | sb03ov | 0.41 (1) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb03/sb03oy.rs` | sb03oy | 0.30 (1) | fixed 2x2/4x4 or 4x4/16x16 dense solve with scalar scaling checks; tiny sizes, sequential |
| `src/s/sb03/sb03pd.rs` | sb03pd | 0.92 (64) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb03/sb03sx.rs` | sb03sx | 1.25 (1024) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb03/sb03sy.rs` | sb03sy | 1.40 (256) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb03/sb03ud.rs` | sb03ud | 2.16 (64) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb04/sb04mr.rs` | sb04mr | 1.44 (1024) | packed Hessenberg elimination on single vector via index macros and pivot bookkeeping; sequential, O(m^2) per solve |
| `src/s/sb04/sb04mw.rs` | sb04mw | 1.23 (1024) | packed Hessenberg elimination on single vector via index macros and pivot bookkeeping; sequential, O(m^2) per solve |
| `src/s/sb04/sb04nx.rs` | sb04nx | 1.40 (512) | small m x m 2m-block Hessenberg/quasi-triangular solves per column; Givens chains plus dtrsv, control-bound |
| `src/s/sb04/sb04ny.rs` | sb04ny | 1.27 (512) | small m x m 2m-block Hessenberg/quasi-triangular solves per column; Givens chains plus dtrsv, control-bound |
| `src/s/sb04/sb04od.rs` | sb04od | 0.78 (64) | O(n) polynomial recurrences, sequential dependency or small O(n^2) control-bound |
| `src/s/sb04/sb04px.rs` | sb04px | 0.45 (1) | fixed 2x2/4x4 or 4x4/16x16 dense solve with scalar scaling checks; tiny sizes, sequential |
| `src/s/sb04/sb04py.rs` | sb04py | 1.06 (256) | blocked quasi-triangular solve with 1x1/2x2 blocks; strided row accesses, tiny kb/lb, serial dot sums |
| `src/s/sb04/sb04qr.rs` | sb04qr | 1.12 (1024) | packed Hessenberg elimination on single vector via index macros and pivot bookkeeping; sequential, O(m^2) per solve |
| `src/s/sb04/sb04rv.rs` | sb04rv | 1.84 (1024) | small m x m 2m-block Hessenberg/quasi-triangular solves per column; Givens chains plus dtrsv, control-bound |
| `src/s/sb04/sb04rw.rs` | sb04rw | 1.04 (1024) | small m x m 2m-block Hessenberg/quasi-triangular solves per column; Givens chains plus dtrsv, control-bound |
| `src/s/sb04/sb04rx.rs` | sb04rx | 1.30 (512) | small m x m 2m-block Hessenberg/quasi-triangular solves per column; Givens chains plus dtrsv, control-bound |
| `src/s/sb04/sb04ry.rs` | sb04ry | 2.19 (1024) | small m x m 2m-block Hessenberg/quasi-triangular solves per column; Givens chains plus dtrsv, control-bound |
| `src/s/sb06/sb06nd.rs` | sb06nd | 4.15 (128) | Householder/rotation staircase chains over small blocks; sequential dependency |
| `src/s/sb08/sb08cd.rs` | sb08cd | 1.54 (16) | O(n) polynomial recurrences, sequential dependency or small O(n^2) control-bound |
| `src/s/sb08/sb08ed.rs` | sb08ed | 2.06 (16) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb08/sb08md.rs` | sb08md | 1.15 (8) | O(n) polynomial recurrences, sequential dependency or small O(n^2) control-bound |
| `src/s/sb08/sb08my.rs` | sb08my | 1.21 (64) | O(n) polynomial recurrences, sequential dependency or small O(n^2) control-bound |
| `src/s/sb08/sb08nd.rs` | sb08nd | 0.75 (8) | O(n) polynomial recurrences, sequential dependency or small O(n^2) control-bound |
| `src/s/sb08/sb08ny.rs` | sb08ny | 1.36 (64) | O(1)/tiny scalar or small fixed-size wrapper; no vectorizable loop |
| `src/s/sb09/sb09md.rs` | sb09md | 1.63 (1024) | O(n) polynomial recurrences, sequential dependency or small O(n^2) control-bound |
| `src/s/sb10/sb10yd.rs` | sb10yd | – | frequency-response data fitting: O(lendat) magnitude/phase loops with sqrt/atan and scalar bookkeeping; trig/callback-bound |
| `src/s/sg03/sg03ax.rs` | sg03ax | 0.70 (128) | blocked quasi-triangular solve with 1x1/2x2 blocks; strided row accesses, tiny kb/lb, serial dot sums |
| `src/s/sg03/sg03ay.rs` | sg03ay | 0.60 (128) | blocked quasi-triangular solve with 1x1/2x2 blocks; strided row accesses, tiny kb/lb, serial dot sums |
| `src/s/sg03/sg03bd.rs` | sg03bd | 1.59 (1024) | blocked quasi-triangular solve with 1x1/2x2 blocks; strided row accesses, tiny kb/lb, serial dot sums |
| `src/s/sg03/sg03bu.rs` | sg03bu | 1.17 (1024) | small scalar wrapper/helper |
| `src/s/sg03/sg03bv.rs` | sg03bv | 1.07 (1024) | dot t += x[k,j]*a22[k,i] over short blocks plus drotg chains; block-bound, sequential |
| `src/s/sg03/sg03bw.rs` | sg03bw | 1.11 (128) | blocked quasi-triangular solve with 1x1/2x2 blocks; strided row accesses, tiny kb/lb, serial dot sums |
| `src/s/sg03/sg03bx.rs` | sg03bx | 0.38 (1) | fixed 2x2/4x4 or 4x4/16x16 dense solve with scalar scaling checks; tiny sizes, sequential |
| `src/s/sg03/sg03by.rs` | sg03by | 0.69 (1) | fixed 2x2/4x4 or 4x4/16x16 dense solve with scalar scaling checks; tiny sizes, sequential |
| `src/t/tb01/tb01pd.rs` | TB01PD | 1.76 (1024) | Orchestrator calling tb01id, tb01ud, tb01xd, ab07md; no own hot loop. |
| `src/t/tb01/tb01td.rs` | TB01TD | 0.68 (256) | Calls dgebal and tb01ty; own loops are O(n*m) swaps and scalings with tiny sizes. |
| `src/t/tb01/tb01vy.rs` | TB01VY | 0.85 (128) | Parameter-to-matrix conversion; per-reflector loops over short l, row-shifting strided w updates, O(n^2 l) with tiny l. |
| `src/t/tb01/tb01xd.rs` | TB01XD | 7.03 (1024) | Strided anti-diagonal element swap with band test, gather/memory bound; ratio 7x is access pattern not arithmetic; not SIMD-friendly. |
| `src/t/tb01/tb01yd.rs` | TB01YD | 7.14 (1024) | Index-reversal copy of A (Mat::from_fn gather) and row swaps; permutation/memory bound, no arithmetic. |
| `src/t/tb03/tb03ad.rs` | TB03AD | 1.50 (1024) | Orchestrator of tb01id, tb01ud, ab07md, tb03ay and coefficient copies; no own hot loop. |
| `src/t/tb04/tb04ad.rs` | TB04AD | 1.43 (1024) | Dispatcher around tb04ay, ab07md, tb01xd and copies; control-bound. |
| `src/t/tb04/tb04ay.rs` | TB04AY | 1.15 (1024) | Per-output tb01zd calls plus scalar recurrences on polynomial coefficients of length nminl; sequential dependencies, small. |
| `src/t/tb04/tb04bd.rs` | TB04BD | 1.64 (1024) | Orchestrates tb01id, tb01zd, mc01pd and siso_sweep per I/O pair; dominated by Schur/QR in other modules. |
| `src/t/tb04/tb04bx.rs` | TB04BX | 1.06 (128) | Gain from one LU solve (mb02sd/mb02rd) plus O(n) scalars; LU lives outside this directory. |
| `src/t/tb04/tb04cd.rs` | TB04CD | 1.45 (1024) | Wrapper over tb01id and siso_sweep (QR eigenvalues, tb01zd); callback and control dominated. |
| `src/t/tb05/tb05ad.rs` | TB05AD | 2.44 (256) | Hot work is complex Hessenberg LU/solve in mb02sz/mb02rz/mb02tz (other dir, candidate there); own loops O(n*m*p) complex dot, small. |
| `src/t/tc01/tc01od.rs` | TC01OD | 0.18 (1024) | Transposes small coefficient matrices into new allocations; memory-bound, no arithmetic. |
| `src/t/tc04/tc04ad.rs` | TC04AD | 0.38 (128) | Builds state-space from polynomial coefficients; dgetrf/dgecon on small P0 and O(index) element copies. |
| `src/t/tc05/tc05ad.rs` | TC05AD | 0.60 (256) | Complex Horner evaluation (short recurrences) plus zgetrf/zgetrs on pwork-size matrix; sequential, small. |
| `src/t/td03/td03ad.rs` | TD03AD | 1.24 (8) | Wrapper over td03ay, tb03ad, tb01xd, ab07md; no own hot loop. |
| `src/t/td03/td03ay.rs` | TD03AY | 0.87 (1024) | Coefficient scatter with idamax-style scans over short rows and scalar scaling; O(n*p) control logic. |
| `src/t/td04/td04ad.rs` | TD04AD | 1.58 (8) | Wrapper over td03ay and tb01pd minimal realization; no own hot loop. |
| `src/t/td05/td05ad.rs` | TD05AD | 0.43 (64) | Scalar polynomial Horner at one frequency; O(degree) sequential recurrence. |
| `src/t/tf01/tf01od.rs` | TF01OD | 18.71 (1024) | Block Hankel fill via per-block copy_from of memcpy-like blocks; memory/overhead bound, no arithmetic. |
| `src/t/tf01/tf01pd.rs` | TF01PD | 19.96 (1024) | Block Toeplitz fill via per-block copy_from; memory/overhead bound, no arithmetic. |
| `src/t/tf01/tf01qd.rs` | TF01QD | 0.94 (1024) | Markov recurrence: serial dependency across k, strided h(i,(k-l)*nb+j) row access with stride nb. |
| `src/t/tg01/tg01ad.rs` | TG01AD | 1.27 (256) | Generalized balancing with log10 per element and strided row/col scans; transcendental and iteration-control bound. |
| `src/t/tg01/tg01bd.rs` | TG01BD | 0.86 (256) | Hessenberg-triangular via Givens chains (dlartg + drot row/col rotations); sequential dependencies, rot_rows strided. |
| `src/t/tg01/tg01hd.rs` | TG01HD | 1.15 (128) | Thin wrapper calling tg01hx twice; no own loops. |
| `src/t/tg01/tg01id.rs` | TG01ID | 0.85 (128) | Wrapper: ab07md dual, E transpose swap (strided O(n^2)), two tg01hx calls; no arithmetic hot loop. |
| `src/t/tg01/tg01jd.rs` | TG01JD | 0.99 (128) | Orchestrator over tg01ad, tg01hx and ab07md/tb01xd phases; control-bound. |
| `src/u/ud01/fortran_io.rs` | fortran_io | – | Fortran-style text parsing and tokenizing for example data files; string-bound. |
| `src/u/ud01/ud01bd.rs` | ud01bd | 0.88 (128) | Reads polynomial matrices from text; parse-bound I/O. |
| `src/u/ud01/ud01cd.rs` | ud01cd | 0.57 (128) | Reads polynomial matrices from text; parse-bound I/O. |
| `src/u/ud01/ud01dd.rs` | ud01dd | 0.52 (128) | Reads sparse polynomial matrix entries from text; parse-bound I/O. |
| `src/u/ud01/ud01md.rs` | ud01md | 1.20 (128) | Reads polynomial matrix from text; parse-bound I/O. |
| `src/u/ud01/ud01nd.rs` | ud01nd | 1.02 (128) | Reads polynomial matrix from text; parse-bound I/O. |
| `src/aux.rs` | delctg/select | – | Constant-true selector callbacks; O(1). |
| `src/la/dgebal.rs` | dgebal | – | Iterative balancing: row-strided abs sums, idamax, serial scaling decisions; O(n^2) per sweep, control-bound. |
| `src/la/dgeequ.rs` | dgeequ | – | O(mn) min/max scan with row/column scale vectors; memory-bound, one pass. |
| `src/la/dgees.rs` | dgees | – | Francis QR sweeps with 3-element reflectors and Givens-like row/col rotations; short strided loops, sequential. |
| `src/la/dgerfs.rs` | dgerfs | – | Residual loop reads opa(i,k) via closure, possibly row-strided, plus dgetrs solves; few refinement iterations. |
| `src/la/dhseqr.rs` | dhseqr | – | Francis double-shift sweeps: 3-element reflectors, short rotation loops (rot on slices, small), sequential bulge chasing. |
| `src/la/dlacn2.rs` | dlacn2 | – | Hager estimator O(n) per iteration with callback matvec; callback dominated. |
| `src/la/dlacon.rs` | dlacon | – | Same estimator as dlacn2; O(n) plus callback. |
| `src/la/dladiv.rs` | dladiv | – | O(1) scalar complex division. |
| `src/la/dlaexc.rs` | dlaexc | – | Swaps 1x1/2x2 blocks: tiny dense work, rot_rows/rot_cols over O(n) only, sequential. |
| `src/la/dlag2.rs` | dlag2 | – | 2x2 fixed size scalar. |
| `src/la/dlaln2.rs` | dlaln2 | – | 1x1/2x2 scalar solve. |
| `src/la/dlamch.rs` | dlamch | – | Constant lookup. |
| `src/la/dlansy.rs` | dlansy | – | Index-swapped symmetric access via closure, serial sums, hypot-free but low priority; one-off norm. |
| `src/la/dlantr.rs` | dlantr | – | Thin wrapper over norm_of with triangle predicate; one-off O(n^2). |
| `src/la/dlanv2.rs` | dlanv2 | – | 2x2 Schur standardization scalar. |
| `src/la/dlapy2.rs` | dlapy2 | – | O(1) scalar. |
| `src/la/dlapy3.rs` | dlapy3 | – | O(1) scalar. |
| `src/la/dlarnv.rs` | dlarnv | – | Sequential LCG recurrence (seed update), data-generation dominated. |
| `src/la/dlartg.rs` | dlartg | – | O(1) scalar rotation generator. |
| `src/la/dlasv2.rs` | dlasv2 | – | 2x2 scalar SVD. |
| `src/la/dlasy2.rs` | dlasy2 | – | Fixed 2x2/4x4 Sylvester solve with pivoting. |
| `src/la/dlatrs.rs` | dlatrs | – | Scaled triangular solve with overflow guards, idamax, branches per step; sequential. |
| `src/la/dnrm2.rs` | dnrm2 | – | Scaled sum-of-squares recurrence is a serial dependency with divisions; SIMD would change bits. |
| `src/la/dpotrs.rs` | dpotrs | – | Row-oriented dot per i via closure g(), serial reductions, strided for one triangle; reorder changes bits. |
| `src/la/dpttrf.rs` | dpttrf | – | Tridiagonal LDL recurrence, O(n) sequential. |
| `src/la/dpttrs.rs` | dpttrs | – | Tridiagonal substitution recurrence, O(n) per rhs. |
| `src/la/drotg.rs` | drotg | – | O(1) scalar with branches. |
| `src/la/dsycon.rs` | dsycon | – | Estimator wrapper around dsytrs solves; callback dominated. |
| `src/la/dsycon_est.rs` | dsycon_est | – | DLACN2 loop with dsytrs callbacks; callback dominated. |
| `src/la/dsytrf.rs` | dsytrf | – | Bunch-Kaufman with pivot search, row/col interchanges, 1x1/2x2 steps; branchy and strided. |
| `src/la/dsytri.rs` | dsytri | – | Pivoted symmetric inverse with 1x1/2x2 blocks and strided access; control-bound. |
| `src/la/dsytrs.rs` | dsytrs | – | Pivoted block solve with swaps; per-rhs axpys short and strided, control-bound. |
| `src/la/dtgex2.rs` | dtgex2 | – | Swaps 1x1/2x2 generalized blocks; tiny dense work plus faer QR on small matrix. |
| `src/la/dtgsen.rs` | dtgsen | – | Block reordering driver calling dtgex2; control-bound. |
| `src/la/dtgsy2.rs` | dtgsy2 | – | Small 8x8 LU/solve (dgetc2, dgesc2, dlatdf) on fixed-size blocks. |
| `src/la/dtgsyl.rs` | dtgsyl | – | Block loops with small Kronecker solves; control-bound, short loops. |
| `src/la/dtrexc.rs` | dtrexc | – | Reorders blocks via dlaexc calls; control-bound. |
| `src/la/dtrsen.rs` | dtrsen | – | Selects and reorders via dtrexc; control-bound. |
| `src/la/dtrsv.rs` | dtrsv | – | Row-oriented dot per i via closure el() with transposed strided access; sequential substitution; recast to column axpy would change bits. |
| `src/la/dtrsyl.rs` | dtrsyl | – | Block-wise Sylvester with 1x1/2x2 solves; small dense products, short loops. |
| `src/la/dtrtrs.rs` | dtrtrs | – | Row-oriented dot per i with closure at() (strided for no-trans); serial reductions; column-axpy rewrite changes bits. |
| `src/la/idamax.rs` | idamax | – | O(n) first-max argmax with data-dependent updates; SIMD possible but small gain. |
| `src/la/level3.rs` | triangle | – | Element-wise masked copy O(n^2), branchy, allocation-bound, minor. |
| `src/la/level3.rs` | update_triangle | – | O(n^2) indexed triangle update, small vs the O(n^3) matmul it follows. |
| `src/la/zgecon.rs` | zgecon | – | Complex estimator with solves via callbacks; complex scalar loops, few iterations. |
| `src/la/zgetrs.rs` | zgetrs | – | Complex substitution with per-column loops; moderate O(n^2*nrhs), complex serial dots. |
| `src/la/zlacn2.rs` | zlacn2 | – | Complex Hager estimator, O(n) per iteration plus callback. |

