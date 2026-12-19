//! Criterion benchmarks: Rust vs Fortran for every routine in `cases::all()`.
//!
//! Run: `cargo bench -p rlicot-ref` (all), `cargo bench -p rlicot-ref -- mb01td`
//! (one routine). Reports land in `target/criterion/<routine>/`.

use std::cell::OnceCell;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use rlicot_ref::{cases, rng};

/// Purpose: Time each routine's Rust and Fortran implementations on identical inputs.
/// Rationale: iter_batched clones a fresh input per call, so in-place routines are never timed on their own output.
/// Assumptions: Input construction (`make`) is excluded from the measurement; both languages get the input from seed 0.
/// Constraints: Fortran links reference BLAS, so results compare SLICOT code paths, not BLAS tuning.
/// Reference: Req: SRS-VERIF-002, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
fn rust_vs_fortran(c: &mut Criterion) {
    for case in cases::all() {
        let mut group = c.benchmark_group(case.name);
        for &n in case.sizes {
            /* Rationale: criterion only calls a closure whose id passes the filter, so building the
             * input inside it keeps `cargo bench -- <routine>` from constructing every Case's inputs.
             * Criterion calls each closure once per sample, so the input is built once and cached. */
            let input = OnceCell::new();
            let input = || input.get_or_init(|| (case.make)(n, &mut rng(0)));
            group.bench_function(BenchmarkId::new("rust", n), |b| {
                let p = input();
                b.iter_batched_ref(|| p.clone(), |p| (case.rust)(p), BatchSize::LargeInput)
            });
            group.bench_function(BenchmarkId::new("fortran", n), |b| {
                let p = input();
                b.iter_batched_ref(|| p.clone(), |p| (case.fortran)(p), BatchSize::LargeInput)
            });
        }
        group.finish();
    }
}

criterion_group!(benches, rust_vs_fortran);
criterion_main!(benches);
