//! One adapter per ported routine: build inputs, call Rust, call Fortran.
//!
//! To cover a new routine: write `make`, `rust`, `fortran` functions below and
//! add a `Case` to `ALL`. `tests/coverage.rs` fails until every public
//! routine of `rlicot` is listed here.

use crate::{BENCH_SIZES, Case, Problem, SCALAR_SIZES, Status, dim, ffi, ld, random_mat};
use faer::Mat;
use rand::Rng;
use rand::rngs::SmallRng;
use rlicot::m::{ma01, ma02, mb01};

/// Purpose: The single registry every harness iterates.
/// Rationale: One list keeps comparison, benchmarks and coverage in step.
/// Reference: Req: SRS-VERIF-001, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
/// Reference: Req: SRS-VERIF-002, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
/// Reference: Req: SRS-VERIF-003, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
pub const ALL: &[Case] = &[
    Case {
        name: "ma01ad",
        sizes: SCALAR_SIZES,
        tol_k: 4.0,
        bitwise: false,
        make: ma01ad_make,
        illegal: &[],
        rust: ma01ad_rust,
        fortran: ma01ad_fortran,
        ..Case::DEFAULT
    },
    Case {
        name: "ma02ad",
        sizes: BENCH_SIZES,
        tol_k: 0.0,
        bitwise: true,
        make: ma02ad_make,
        illegal: &[],
        rust: ma02ad_rust,
        fortran: ma02ad_fortran,
        ..Case::DEFAULT
    },
    Case {
        name: "mb01td",
        sizes: BENCH_SIZES,
        tol_k: 8.0,
        bitwise: false,
        make: mb01td_make,
        illegal: &[],
        rust: mb01td_rust,
        fortran: mb01td_fortran,
        ..Case::DEFAULT
    },
];

// ---- MA01AD: complex square root. scalars = [xr, xi, yr, yi] ----

fn ma01ad_make(_: usize, rng: &mut SmallRng) -> Problem {
    Problem {
        scalars: vec![rng.random_range(-1e3..1e3), rng.random_range(-1e3..1e3), 0.0, 0.0],
        ..Default::default()
    }
}

fn ma01ad_rust(p: &mut Problem) -> Status {
    let (yr, yi) = ma01::ma01ad(p.scalars[0], p.scalars[1]);
    p.scalars[2..].copy_from_slice(&[yr, yi]);
    Status::Ok
}

fn ma01ad_fortran(p: &mut Problem) -> Status {
    let [mut xr, mut xi, mut yr, mut yi] = p.scalars[..] else { unreachable!() };
    unsafe { ffi::ma01ad_(&mut xr, &mut xi, &mut yr, &mut yi) };
    p.scalars[2..].copy_from_slice(&[yr, yi]);
    Status::Ok
}

// ---- MA02AD: (partial) transpose. mats = [A, B]; ints = [job] ----

const JOBS: [(ma02::Part, u8); 3] = [(ma02::Part::Upper, b'U'), (ma02::Part::Lower, b'L'), (ma02::Part::Full, b'F')];

fn ma02ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n + n / 2;
    Problem {
        mats: vec![random_mat(rng, m, n), Mat::zeros(n, m)],
        ints: vec![rng.random_range(0..3)],
        ..Default::default()
    }
}

fn ma02ad_rust(p: &mut Problem) -> Status {
    let [a, b] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&ma02::ma02ad(JOBS[p.ints[0] as usize].0, a.as_ref(), b.as_mut()))
}

fn ma02ad_fortran(p: &mut Problem) -> Status {
    let [a, b] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n, mut lda, mut ldb) = (dim(a.nrows()), dim(a.ncols()), ld(a), ld(b));
    let job = JOBS[p.ints[0] as usize].1;
    unsafe {
        ffi::ma02ad_(&job, &mut m, &mut n, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, 1);
    }
    Status::Ok
}

// ---- MB01TD: product of quasi-triangular matrices. mats = [A, B] ----

fn mb01td_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut a = random_mat(rng, n, n);
    let mut b = random_mat(rng, n, n);
    // Same quasi-triangular structure: a 2x2 block every third row, else triangular.
    for j in 0..n {
        for i in j + 1..n {
            let block = i == j + 1 && j % 3 == 0;
            if !block {
                a[(i, j)] = 0.0;
                b[(i, j)] = 0.0;
            }
        }
    }
    Problem { mats: vec![a, b], ..Default::default() }
}

fn mb01td_rust(p: &mut Problem) -> Status {
    let [a, b] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&mb01::mb01td(a.as_ref(), b.as_mut()))
}

fn mb01td_fortran(p: &mut Problem) -> Status {
    let [a, b] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut lda, mut ldb, mut info) = (dim(a.nrows()), ld(a), ld(b), 0);
    let mut dwork = vec![0.0; a.nrows().max(1)];
    unsafe {
        ffi::mb01td_(&mut n, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, dwork.as_mut_ptr(), &mut info);
    }
    Status::from_info(info)
}
