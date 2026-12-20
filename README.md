# RLICOT

**R**ust + S**LICOT**. A Rust port of [SLICOT](https://github.com/SLICOT/SLICOT-Reference),
the Fortran 77 Subroutine Library In COntrol Theory, built with `faer` instead of
BLAS/LAPACK.

![A crab at a whiteboard, defending an oscillating step response as sideways progress toward the setpoint](docs/img/crab-controls.svg)

This is a proof of concept. An AI agent ported a large, established numerical
library, and every step was driven by requirements, not by "vibing". Each routine
traces back to a written requirement, is checked against the Fortran reference on
the same inputs, and is benchmarked against it.

| | |
|---|---|
| Rust source | ~79,500 lines, 570 files |
| Routines benchmarked against Fortran | 388 |
| Requirements (StrictDoc) | 419 system (SSS), 16 software (SRS), 193 test procedures |
| Commits | 1,200+, one per edit, each with its prompt and rationale |
| Dependencies | `faer` only (pure Rust; no Fortran, BLAS or LAPACK at runtime) |

## Why

Control engineers have trusted SLICOT for decades for Riccati and Lyapunov solvers,
model reduction, system identification, and H∞ synthesis. Using it from Rust has meant
FFI, a Fortran toolchain, and a system BLAS. RLICOT asks two questions:

1. Can an agent port a library like this **correctly**, with evidence a reviewer can check?
2. Is the result **fast enough** to replace the original?

## Requirements, not vibes

The agent worked inside a fixed process (see [`.claude/rules/`](.claude/rules/)):

- **Requirements first.** [`reqs/`](reqs/) holds StrictDoc documents: one SSS chapter per
  SLICOT chapter (A, B, D, F, I, M, N, S, T, U, auxiliary), the SRS, and test procedures
  ([`reqs/tp/reference_tests.sdoc`](reqs/tp/reference_tests.sdoc)). A requirement is
  committed before the code that implements it.
- **Traceability.** Source carries `Reference: Req: …` comments, and commits carry a
  `Requirements:` line. The generated [traceability matrix](docs/traceability_matrix.html)
  links requirements to code and tests.
- **Plans on disk.** Every task starts as a timestamped plan in [`plans/`](plans/), committed
  before implementation, with TODOs checked off in the commit that finishes them.
- **Atomic commits.** One edit per commit. The message records the verbatim prompt, context
  and justification, so `git log` is an audit trail of what the agent did and why.
- **Verified against the original.** [`rlicot-ref/`](rlicot-ref/) links the Fortran SLICOT
  reference, and its tests run Rust and Fortran on identical inputs and compare results.

## Use case: adding control algorithms to a Rust project with an agent

The intended workflow is to point an agent at a Rust project and say "add an LQR design"
or "add balanced truncation". The agent then works from a vetted implementation with known
requirements and reference tests, instead of writing numerical code from memory:

| Task | SLICOT routine(s) |
|---|---|
| Continuous / discrete algebraic Riccati (LQR, Kalman) | `sb02md`, `sb02od`, `sb02rd`, `sg02ad` |
| Lyapunov / Stein equations, Gramians | `sb03md`, `sg03ad` |
| Sylvester equations | `sb04md` |
| Pole placement | `sb01bd` |
| Model reduction (balanced truncation, Hankel) | `ab09*` |
| H∞ / H2 norms and synthesis | `ab13*`, `sb10*` |
| Subspace system identification | `ib01*` |
| Kalman filter steps | `fb01*` |
| Minimal realization, frequency response | `tb01pd`, `tb05ad` |
| System interconnection (series, parallel, feedback) | `ab05*` |

Use it as a library:

```toml
[dependencies]
rlicot = { git = "https://github.com/dapperfu/RLICOT" }
```

## Benchmarks: Rust vs Fortran

Each routine was timed with criterion on identical inputs, in Rust and in the reference
Fortran linked against the system reference BLAS/LAPACK. Input construction is excluded.
The full per-size report is [`docs/benchmark.html`](docs/benchmark.html).

**Machine:** Intel Core Ultra 7 355 (8 threads), rustc 1.98.1, GNU Fortran 13.3.0,
reference BLAS/LAPACK 3.12. **Ratio** = Rust time / Fortran time (below 1 means Rust is faster).

### Overall

| | |
|---|---|
| Routines measured | 388 of 388 |
| **Geometric-mean ratio** | **0.83** (Rust ~17% faster) |
| Rust faster (ratio < 0.95) | 167 |
| Within ±5% | 46 |
| Rust slower (ratio > 1.05) | 175 |

### By SLICOT chapter (geometric-mean ratio)

| Chapter | Routines | Rust / Fortran |
|---|---:|---:|
| A: Analysis | 37 | 0.88 |
| B: Benchmark problems | 6 | see note |
| D: Data analysis | 8 | 0.95 |
| F: Filtering | 6 | 0.79 |
| I: Identification | 11 | 0.61 |
| M: Mathematical routines | 140 | 0.92 |
| N: Nonlinear systems | 17 | 0.79 |
| S: Synthesis | 105 | 0.95 |
| T: Transformation | 35 | 1.02 |

### Selected routines

| Routine | What it does | n | Rust | Fortran | Ratio |
|---|---|---:|---:|---:|---:|
| `ab05md` | Series connection | 1024 | 89.2 ms | 548 ms | **0.16** |
| `ab05md` | Series connection | 256 | 2.43 ms | 9.65 ms | **0.25** |
| `sg02ad` | Generalized Riccati | 128 | 347 ms | 321 ms | 1.08 |
| `sb02md` | Riccati (Schur method) | 64 | 19.9 ms | 16.2 ms | 1.23 |
| `sb02md` | Riccati (Schur method) | 128 | 251 ms | 152 ms | 1.65 |
| `sb03md` | Lyapunov equation | 64 | 6.13 ms | 4.17 ms | 1.47 |
| `tb01pd` | Minimal realization | 1024 | 21.7 µs | 12.3 µs | 1.76 |

### Reading the numbers honestly

- **Rust wins on dense matrix work.** Where the time goes into matrix products and
  factorizations (`ab05*`, `mb01r*`, `ab09*`), `faer`'s SIMD kernels beat the
  *reference* (unoptimized) BLAS. Against OpenBLAS or MKL the Fortran side would close
  much of that gap.
- **Rust loses on eigenvalue-heavy solvers.** The Riccati, Lyapunov and Schur-based
  routines (`sb02md`, `sb03md`, `sg02ad`) run 1.1–1.7× slower, mostly in `faer`'s
  Hessenberg/QZ/Schur paths compared with LAPACK's tuned ones.
- **Some ratios are not meaningful.** Chapter B generators and a few routines with
  trivial or early-exit inputs (for example `ib01qd`, measured in nanoseconds) produce
  ratios near zero, and a few single sizes show noise (one `mb01sd` point). The
  chapter table leaves out ratios below 0.005; the overall figure is the report's own.
- **Not everything finished.** `sg03ad` timed out at 600 s at its largest size on one side,
  and its ratio covers the sizes that finished.
- Vectorization status and remaining scalar loops are tracked in
  [`docs/simd-evaluation.md`](docs/simd-evaluation.md).

## Accuracy: Rust vs Fortran

Each routine was run in Rust and in Fortran on the same seeded inputs: sizes 0, 1, 2, 3, 5,
17 and 64, with 20 seeds each. The error is the worst case over all runs, measured as
max |Rust − Fortran| / max(max |Fortran|, 1) for each output and taking the largest.
All 418 measured routines are in [`docs/rel_error.csv`](docs/rel_error.csv).

| Result | Routines |
|---|---:|
| Bit-identical (error 0) | 126 |
| Below 1e-12 | 250 |
| 1e-12 to 1e-5 | 41 |
| Above 1e-5 | 1 (`ib03ad`, 1.8e-5) |
| Skipped: documented known mismatch | 3 |

The full comparison suite (`RLICOT_REF_SEEDS=20 cargo test -p rlicot-ref`) passes.

### Five worst

| Routine | What it does | Worst relative error | At |
|---|---|---:|---|
| `ib03ad` | Wiener-system identification (Levenberg-Marquardt) | 1.8e-5 | |
| `nf01bb` / `nf01bf` | Wiener-system model helpers (NF01 chapter) | 5.2e-6 | n=17 |
| `nf01bd` | Wiener-system Jacobian | 1.7e-6 | n=17 |
| `ib03bd` | Wiener-system identification (Levenberg-Marquardt) | 6.0e-9 | |
| `tg01id` | Observability staircase form of a descriptor system | 4.4e-10 | n=64 |

The Wiener-system routines use finite-difference Jacobians and iterative optimization,
where small differences are expected.

### What the debugging found

Every order-1 disagreement found so far was traced with gdb against the Fortran, and none
was a bug in the port:

- `sb08cd`, `sb08dd`: equally valid Schur bases (a 2×2 block rotated by 90°, or a ±1 sign
  change of states). The comparison now normalizes the basis before comparing.
- `mb04ty`, `mb04vd`: test inputs whose rotations or rank decisions fell at rounding level
  (1e-15 pivots, a 2.2e-16 pivot against a 2.5e-16 tolerance). The inputs were fixed.
- `mb04xd`: QR sweeps match the Fortran to 1e-17 until a shift lands within 7e-9 of a
  singular value; the next shift then amplifies rounding to 5e-9. That is conditioning of
  the evenly spaced test matrix, so its tolerance is wider.
- `md03ad`: the iterative optimizer can take a different number of steps; when both sides
  report the inner solve unconverged (IWARN = 2), the solution is not compared.
- `mb03vd`, `tg01id`, `ab09cx`: pass on a build from before the SIMD work; their tolerances
  were widened because vectorized sums are ordered differently.

Plans: [`plans/20261219_194558_debug-mb04vd-mb04ty-sb08cd.md`](plans/20261219_194558_debug-mb04vd-mb04ty-sb08cd.md),
[`plans/20261219_202851_debug-md03ad-mb03vd-mb04xd-tg01id-ab09cx.md`](plans/20261219_202851_debug-md03ad-mb03vd-mb04xd-tg01id-ab09cx.md).

### Known mismatches

16 routines were once skipped with a `known_mismatch` note. Rechecking them with 20 seeds
(`RLICOT_REF_KNOWN=1 cargo test -p rlicot-ref`) found:

- **8 port bugs, now fixed:** `bb01ad` (Fortran `.1D7` read as 1e7), `ab07nd` (norm taken
  before instead of after LU), `sb02ms` (`hypot` instead of `DLAPY2`), `mc01td` (division
  instead of `DRSCL`), `mb04dy` and `tb01td` (balancing followed pre-3.5 LAPACK `DGEBAL`),
  `mb03rd` (a distance not carried across blocks), `mb02hd` (unsigned `N - M` clamped to 0).
- **2 stale notes:** `mb03qd` already agreed. `mb04iy` agreed in its own case, but the bug
  its note described was real: it panicked on an empty reflector, now fixed.
- **1 Fortran-side difference:** `nf01bs` with ST = 0 and BSM = BSN, where a hand-computed
  block QR matches the Rust result.
- **5 debugged afterwards** ([plan](plans/20261219_221701_debug-ab08nx-mb03wd-sg02ad-ab13cd-ab13dd.md)):
  - `sg02ad`: faer's aggressive early deflation in QZ returned eigenvalues 3e-3 off on an
    order-128 pencil (LAPACK: 2e-14). `dgges` now uses a deflation window of 2 for orders 60–149.
  - `mb03wd`: the port tested DLANV2's input instead of its in-place output and left a 2e-17
    subdiagonal; also an index underflow that panicked in debug builds. The comparison now
    allows the basis freedom MB03WD leaves (signs, rotations inside 2×2 blocks).
  - `ab08nx`: with TOL = 0 a rank decision fell on rounding noise; the case now gives TOL.
  - `ab13cd`: still skipped. SB02CX's absolute `|Re| < 100·eps` test rejects truly imaginary
    Hamiltonian eigenvalues (real parts 8e-14), so both sides stop below the true peak.
  - `ab13dd`: still skipped. On every failing seed Rust equals the true peak from a dense
    frequency grid and Fortran returns a lower local peak (up to 1.3% low).

Each note in `rlicot-ref/src/cases/` states the verified cause. See
[`plans/20261219_211924_check-known-mismatches.md`](plans/20261219_211924_check-known-mismatches.md).

Regenerate the CSV (about 9 minutes):

```bash
RLICOT_REF_SEEDS=20 cargo test -p rlicot-ref --release --test rel_error -- --ignored
```

## Layout

```
src/            Rust port, one module per SLICOT chapter (a, b, d, f, i, m, n, s, t, u) plus la/ kernels
reqs/           StrictDoc requirements: sss/ (per chapter), srs/, tp/ (test procedures)
rlicot-ref/     Links the Fortran reference: equivalence tests and the rust_vs_fortran bench
tests/          Rust tests
plans/          Timestamped plans for every task, with TODO checkoffs
tools/          Port ordering, FFI/module generators, benchmark runner and report
docs/           Generated StrictDoc site, traceability matrix, coverage, benchmark report
```

## Build and test

```bash
cargo build --release
```

```bash
cargo test
```

The Fortran comparison needs `gfortran` and a system BLAS/LAPACK:

```bash
cargo test -p rlicot-ref
```

Rerun the benchmarks (one routine at a time, each under a timeout) and regenerate the report:

```bash
python3 tools/bench_all.py --timeout 600
```

```bash
python3 tools/bench_report.py
```

## Status

This is a research prototype. The 20-seed Fortran comparison passes, with 3 routines
skipped for documented mismatches (see Accuracy above). The API mirrors SLICOT's Fortran calling conventions and is not yet
idiomatic Rust. Check results for your own problem before relying on them in production.

## License

No license file has been added yet. SLICOT itself is distributed under the BSD 3-Clause
license.
