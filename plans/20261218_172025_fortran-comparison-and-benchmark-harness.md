# Fortran comparison and benchmark harness

Scaffolding to check every ported RLICOT routine against the Fortran SLICOT
reference (SRS-003) and to benchmark the two against each other. The Fortran
side lives in a separate workspace crate, `rlicot-ref`, so the `rlicot`
library itself never links Fortran (SRS-002).

## Decisions (answers to the planning questions: all defaults)

1. gfortran compiles all of `slicot/src/*.f` into `libslicot.a` (in `rlicot-ref/build.rs`).
2. `rlicot-ref` is not a default workspace member; plain `cargo build`/`cargo test` never needs gfortran.
3. The Fortran side links the system reference `libblas`/`liblapack`.
4. `tools/gen_ffi.py` parses every `.f` header and generates `rlicot-ref/src/ffi.rs`; adapters are hand-written.
5. Comparison uses seeded random inputs and fixed cases.
6. Tolerance is a norm-based bound per routine (`k * n * eps * scale`); bitwise is opt-in.
7. Random inputs come from `rand` with fixed seeds.
8. Benchmarks use `criterion`, one group per routine, Rust vs Fortran, n = 8, 64, 256, 1024.
9. Illegal-argument paths are compared (Rust `Err` vs Fortran `INFO < 0`).
10. A registry test fails when a ported routine has no comparison/benchmark entry.
11. Requirements `SRS-VERIF-001..003` are added before implementation.
12. Layout: workspace crate `rlicot-ref/` with `tests/` and `benches/`.

Prerequisite: `gfortran` must be installed (`sudo apt install gfortran`).

## TODO

- [x] Save this plan to `plans/`
- [x] Add SRS-VERIF requirements to `reqs/srs/rlicot_system.sdoc`
- [x] Write `tools/gen_ffi.py`
- [x] Generate `rlicot-ref/src/ffi.rs`
- [x] Make the root `Cargo.toml` a workspace with `rlicot-ref` as a non-default member
- [x] Create `rlicot-ref` crate (`Cargo.toml`, `build.rs`)
- [x] Add `rlicot-ref/src/lib.rs` with the comparison toolkit (inputs, tolerance, registry)
- [x] Add comparison tests `rlicot-ref/tests/compare.rs`
- [x] Add criterion benchmarks `rlicot-ref/benches/rust_vs_fortran.rs`
- [x] Add coverage registry test `rlicot-ref/tests/coverage.rs`

## Follow-up: adapters for every ported routine

Several routines define only a triangle or band of their output, so `Case`
gains a `clean` step that zeroes unspecified entries before comparison.

- [x] Add `Case::clean` for outputs defined only on a triangle/pattern
- [x] Adapters for MA02BD, MA02CD, MA02DD (pack/unpack), MA02ED, MA02FD, MA02GD, MA02HD
- [x] Adapters for MB01SD, MB01QD, MB01PD
- [x] Adapters for MB01RW, MB01RX, MB01RY, MB01XY, MB01YD, MB01ZD
- [x] Adapters for MB01UD, MB01UW, MB01RU, MB01RD, MB01XD, MB01WD, MB01VD

## Follow-up: illegal-argument inputs

An illegal input must be expressible through the Rust API and trip a Fortran
`INFO < 0` check. Shape errors reach Fortran only as a too-small leading
dimension; faer pads column strides to multiples of 8, so these inputs use an
8-row operand where 9 rows are required. Routines whose Fortran has no INFO
(MA01AD, MA02*, MB01SD), whose Rust has no error path (MB01QD), or whose only
Rust check is one Fortran cannot see (MB01XY/XD squareness) get none.

- [x] Illegal inputs for MB01TD, PD, RU, RD, RW, RX, RY, YD, ZD, UD, UW, VD, WD
