//! Criterion benchmarks: Rust vs Fortran for every routine in `cases::all()`.
//!
//! Run: `cargo bench -p rlicot-ref` (all), `cargo bench -p rlicot-ref -- mb01td`
//! (one routine). Reports land in `target/criterion/<routine>/`.

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use rlicot_ref::{cases, rng};

/// Purpose: Time each routine's Rust and Fortran implementations on identical inputs.
/// Rationale: iter_batched clones a fresh input per call, so in-place routines are never timed on their own output.
/// Assumptions: Input construction (`make`) is excluded from the measurement.
/// Constraints: Fortran links reference BLAS, so results compare SLICOT code paths, not BLAS tuning.
/// Reference: Req: SRS-VERIF-002, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
fn rust_vs_fortran(c: &mut Criterion) {
    for case in cases::all() {
        let mut group = c.benchmark_group(case.name);
        for &n in case.sizes {
            let input = (case.make)(n, &mut rng(0));
            group.bench_with_input(BenchmarkId::new("rust", n), &input, |b, p| {
                b.iter_batched_ref(|| p.clone(), |p| (case.rust)(p), BatchSize::LargeInput)
            });
            group.bench_with_input(BenchmarkId::new("fortran", n), &input, |b, p| {
                b.iter_batched_ref(|| p.clone(), |p| (case.fortran)(p), BatchSize::LargeInput)
            });
        }
        group.finish();
    }
}

criterion_group!(benches, rust_vs_fortran);
criterion_main!(benches);
