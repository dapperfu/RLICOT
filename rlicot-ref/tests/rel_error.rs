//! Observed Rust vs Fortran relative error per routine, written to docs/rel_error.csv.
//!
//! `cargo test -p rlicot-ref --release --test rel_error -- --ignored`
//! `RLICOT_REF_SEEDS` (default 5) sets seeds per size.

use rlicot_ref::{Status, cases, rel_error, rng};
use std::fmt::Write as _;

const SIZES: &[usize] = &[0, 1, 2, 3, 5, 17, 64];

/// Purpose: Record the worst observed relative error of every registered routine against Fortran.
/// Rationale: The README reports measured agreement, not only that each case passed its bound.
/// Assumptions: Same inputs, sizes and cleaning as tests/compare.rs; a status disagreement counts as infinite error.
/// Constraints: Ignored by default so the normal suite is unchanged; rows are sorted worst first.
/// Reference: Req: SRS-VERIF-001, plans/20261219_193143_relative-error-report.md
#[test]
#[ignore]
fn write_rel_error_report() {
    let seeds: u64 = std::env::var("RLICOT_REF_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let mut rows: Vec<(String, f64, String, usize, usize)> = Vec::new();
    for case in cases::all() {
        if case.known_mismatch.is_some() {
            rows.push((case.name.into(), f64::NAN, "skipped (known mismatch)".into(), 0, 0));
            continue;
        }
        let sizes: &[usize] = if case.sizes == rlicot_ref::SCALAR_SIZES { &[1] } else { SIZES };
        let (mut worst, mut at, mut runs) = (0.0f64, String::new(), 0usize);
        for &n in sizes {
            for seed in 0..seeds {
                let input = (case.make)(n, &mut rng(seed));
                let (mut r, mut f) = (input.clone(), input);
                let (rs, fs) = ((case.rust)(&mut r), (case.fortran)(&mut f));
                let e = if rs != fs {
                    f64::INFINITY
                } else if rs == Status::Ok {
                    (case.clean)(&mut r);
                    (case.clean)(&mut f);
                    runs += 1;
                    rel_error(&r, &f)
                } else {
                    0.0
                };
                if e > worst || (e.is_nan() && !worst.is_nan()) {
                    worst = e;
                    at = format!("n={n} seed={seed}");
                }
            }
        }
        let mode = if case.bitwise { "bitwise" } else { "bound" };
        rows.push((case.name.into(), worst, format!("{mode} {at}").trim().into(), runs, (case.tol_k) as usize));
    }
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut csv = String::from("routine,max_rel_error,worst_at,ok_runs,tol_k\n");
    for (name, e, at, runs, k) in &rows {
        writeln!(csv, "{name},{e:e},{at},{runs},{k}").unwrap();
    }
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/rel_error.csv");
    std::fs::write(path, csv).expect("write docs/rel_error.csv");
}
