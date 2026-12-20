# Complete the pure-Rust SLICOT port

Goal (SRS-001, SRS-002): every routine in `slicot/src` in pure Rust on faer.
Done so far: auxiliary, MA, MB01 (30 of 419). Remaining: about 390 routines,
about 70,000 non-comment Fortran lines, plus about 110 BLAS/LAPACK routines
SLICOT calls that faer does not provide one-for-one.

## Sizes (routines / non-comment lines)

| Family | Routines | Lines | Family | Routines | Lines |
|---|---|---|---|---|---|
| MB02 | 34 | 6089 | SB | 109 | 19069 |
| MB03 | 20 | 2013 | AB | 49 | 10699 |
| MB04 | 29 | 3444 | IB | 15 | 4924 |
| MB05 | 5 | 722 | TB | 25 | 3046 |
| MC | 18 | 1188 | SG | 10 | 2804 |
| MD | 7 | 982 | NF | 16 | 2055 |
| TG | 11 | 2028 | BB, BD | 6 | 2944 |
| TF, TD, TC | 15 | 1455 | FB, FD | 6 | 710 |
| DE, DF, DG, DK | 8 | 669 | AG, UD | 8 | 758 |

## LAPACK layer (`src/la/`)

Use faer where it has the operation (LU, Cholesky, QR, SVD, symmetric and
nonsymmetric eigenvalues). Hand-port from reference LAPACK what faer lacks
or where SLICOT depends on the exact output form:

- Householder: DLARFG, DLARF, DLARFX, DLARFT, DLARFB, DGEQRF/DORMQR/DORGQR,
  RQ/QL/LQ variants, DTZRZF/DORMRZ, DGEQP3, DGEHRD/DORGHR/DORMHR, DGEBRD/DORGBR
- Rotations: DLARTG, DROT, DROTG, DLASR, DLANV2, DLASV2
- Schur and QZ: DHSEQR, DGEES, DTREXC/DLAEXC, DTRSEN, DTREVC, DGGES,
  DHGEQZ, DTGEXC, DTGSEN, DLAG2
- Sylvester and condition: DTRSYL, DLASY2, DTGSYL, DLALN2, DLACON, DTRCON,
  DPOCON, DSYCON, DLATRS
- Symmetric: DSYTRF/DSYTRS/DSYTRI/DSYSV, DSYEV(X), packed DPP*, DSP*
- Complex (Z*): only what the routines that call them need
- Each `la` routine gets unit tests against faer's dense results where possible.

## Order

Bottom-up by call graph, generated from the Fortran CALL statements
(`tools/` script; UNIX rule: generate, don't hand-list):

1. `la` layer, routine by routine, as the next SLICOT routine needs it
2. Chapter M rest: MB02, MB03, MB04, MB05, MC, MD
3. T (transformations), then A (analysis), then S (synthesis), then
   F, I, N, D, U, BB/BD benchmark generators
4. Each routine with an example in `slicot/examples` gets its TP reference test
   with the `.dat`/`.res` data embedded.

## Questions (proposed default in brackets)

1. Execution: one routine at a time in this session and later sessions, or a
   multi-agent workflow split by family (faster, many more tokens)? [ask user]
2. Port style: compute the documented result with faer when the Fortran is
   only a loop-level optimisation, line-by-line port when the algorithm
   matters (Schur reordering, QZ, structured factorisations)? [yes]
3. Bit-level agreement with Fortran output? [no; SRS-003 tolerance]
4. Complex routines: `faer::c64`? [yes]
5. User callbacks (FCN in MD03, SELECT in Schur ordering): Rust closures? [yes]
6. Routines returning IWARN: `Result<(T, Warning)>` style return? [yes]
7. Fortran workspace queries (LDWORK = -1): dropped (SRS-006)? [yes]
8. Out-of-memory-sized problems: no special handling? [yes]
9. Deprecated SLICOT routines still in `src/` (e.g. DTZRQF users): port anyway? [yes]
10. BB benchmark data generators: port the embedded data tables? [yes]
11. A reference test failure: stop and debug with rust-gdb before moving on? [yes]
12. Commit per routine as for MB01? [yes]

## TODO

- [x] Save this plan to `plans/`
- [x] Call-graph generator listing routines in dependency order
- [ ] `la` layer additions (as needed by each routine below)
- [ ] MB02
- [x] MB03
- [ ] MB04
- [ ] MB05
- [ ] MC
- [ ] MD
- [ ] TB, TC, TD, TF, TG
- [ ] AB, AG
- [ ] SB, SG
- [ ] FB, FD, IB
- [ ] NF
- [ ] DE, DF, DG, DK, UD
- [x] BB, BD
- [ ] All TP reference tests from `slicot/examples`

## Follow-up: port the remaining 112 routines and their example tests

Request: rewrite all Fortran example tests (`slicot/examples/T*.f`) in Rust.
123 of 193 exist as `tests/tp_*.rs`. Of the other 70, MB04OD and MD03BD test
ported routines; 68 test drivers with no port. The user chose to port them.
`tools/port_order.py --todo` lists 112 unported routines in 5 dependency levels.

Answers (defaults from the questions above still apply): parallel agents, one
wave per dependency level, merged into `main` between waves; each agent ports
its routines, writes the TP test when an example exists, and adds comparison
cases to its own `rlicot-ref/src/cases/pNN.rs`.

- [x] TP tests for MB04OD and MD03BD
- [x] Wave 0 (40 routines, no unported callees): merged; unit, TP, coverage and 20-seed comparison pass on main
- [x] Wave 1 (22): merged; unit, TP, coverage and 20-seed comparison pass on main
- [x] Wave 2 (17): merged; unit, TP, coverage and 20-seed comparison pass on main
- [x] Wave 3 (20): merged; unit, TP, coverage and 20-seed comparison pass on main (Fortran linked to reference BLAS/LAPACK; 5 tolerances loosened for the vectorized la kernels)
- [x] Wave 4 (13): merged; unit, TP, coverage and 20-seed comparison pass on main
- [x] Coverage, comparison and all TP tests pass on `main` (all 193 slicot/examples programs have Rust tests; no unported routines remain)
