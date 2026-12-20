//! Rust vs Fortran comparison for every routine in `cases::all()`.
//!
//! `RLICOT_REF_SEEDS` (default 20) sets how many seeded inputs each routine
//! gets; `RLICOT_REF_ONLY=mb01td` limits the run to one routine.
//! `RLICOT_REF_KNOWN=1` also runs the cases marked `known_mismatch`.

use rlicot_ref::{Case, Status, cases, compare, rng};

const SIZES: &[usize] = &[0, 1, 2, 3, 5, 17, 64];

/// Purpose: Check every registered routine against Fortran on seeded inputs and illegal arguments.
/// Rationale: One test reports all mismatches together instead of stopping at the first routine.
/// Assumptions: The Fortran reference is the oracle (SRS-003).
/// Reference: Req: SRS-VERIF-001, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
#[test]
fn rust_matches_fortran() {
    let seeds: u64 = std::env::var("RLICOT_REF_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(20);
    let only = std::env::var("RLICOT_REF_ONLY").ok();
    /* Purpose: Run the known_mismatch cases on request, to check whether their notes are still true.
     * Reference: plans/20261219_211924_check-known-mismatches.md */
    let known = std::env::var("RLICOT_REF_KNOWN").is_ok_and(|v| v == "1");
    let mut failures = Vec::new();
    for case in cases::all().filter(|c| only.as_deref().is_none_or(|o| o == c.name)) {
        if let Some(why) = case.known_mismatch.filter(|_| !known) {
            eprintln!("skipped {} (known mismatch): {why}", case.name);
            continue;
        }
        check_case(case, seeds, &mut failures);
    }
    assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures.join("\n"));
}

fn check_case(case: &Case, seeds: u64, failures: &mut Vec<String>) {
    let sizes: &[usize] = if case.sizes == rlicot_ref::SCALAR_SIZES { &[1] } else { SIZES };
    for &n in sizes {
        for seed in 0..seeds {
            let input = (case.make)(n, &mut rng(seed));
            let (mut r, mut f) = (input.clone(), input);
            let (rs, fs) = ((case.rust)(&mut r), (case.fortran)(&mut f));
            let tag = format!("{} n={n} seed={seed}", case.name);
            if rs != fs {
                failures.push(format!("{tag}: status rust={rs:?} fortran={fs:?}"));
            } else if rs == Status::Ok {
                (case.clean)(&mut r);
                (case.clean)(&mut f);
                if let Err(e) = compare(case, n, &r, &f) {
                    failures.push(format!("{tag}: {e}"));
                }
            }
        }
    }
    for (i, bad) in case.illegal.iter().enumerate() {
        let input = bad();
        let (mut r, mut f) = (input.clone(), input);
        let (rs, fs) = ((case.rust)(&mut r), (case.fortran)(&mut f));
        if rs != Status::IllegalArgument || fs != Status::IllegalArgument {
            failures.push(format!("{} illegal#{i}: rust={rs:?} fortran={fs:?}", case.name));
        }
    }
}
