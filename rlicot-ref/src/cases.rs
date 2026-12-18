//! One adapter per ported routine: build inputs, call Rust, call Fortran.
//!
//! To cover a new routine: write `make`, `rust`, `fortran` functions below and
//! add a `Case` to `ALL`. `tests/coverage.rs` fails until every public
//! routine of `rlicot` is listed here.

use crate::{BENCH_SIZES, Case, Problem, SCALAR_SIZES, Status, dim, ffi, keep_triangle, ld, pick, random_mat};
use rlicot::types::{Side, Uplo};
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
    Case { name: "ma02bd", make: ma02bd_make, rust: ma02bd_rust, fortran: ma02bd_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "ma02cd", make: ma02cd_make, rust: ma02cd_rust, fortran: ma02cd_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "ma02dd_pack", make: ma02dd_make, rust: ma02dd_pack_rust, fortran: ma02dd_pack_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "ma02dd_unpack", make: ma02dd_make, rust: ma02dd_unpack_rust, fortran: ma02dd_unpack_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "ma02ed", make: ma02ed_make, rust: ma02ed_rust, fortran: ma02ed_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "ma02fd", sizes: SCALAR_SIZES, make: ma02fd_make, rust: ma02fd_rust, fortran: ma02fd_fortran, tol_k: 8.0, ..Case::DEFAULT },
    Case { name: "ma02gd", make: ma02gd_make, rust: ma02gd_rust, fortran: ma02gd_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "ma02hd", make: ma02hd_make, rust: ma02hd_rust, fortran: ma02hd_fortran, bitwise: true, ..Case::DEFAULT },
    // <new cases>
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

// ---- MA02 shared mode tables ----

const UPLO: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')];
const SIDE3: [(Side, u8); 3] = [(Side::Left, b'L'), (Side::Right, b'R'), (Side::Both, b'B')];

fn uplo_of(p: &Problem, k: usize) -> (Uplo, u8) {
    pick(&UPLO, p.ints[k])
}

// ---- MA02BD: reverse rows/columns. mats = [A]; ints = [side] ----

fn ma02bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem { mats: vec![random_mat(rng, n, n / 2 + 1)], ints: vec![rng.random_range(0..3)], ..Default::default() }
}

fn ma02bd_rust(p: &mut Problem) -> Status {
    ma02::ma02bd(pick(&SIDE3, p.ints[0]).0, p.mats[0].as_mut());
    Status::Ok
}

fn ma02bd_fortran(p: &mut Problem) -> Status {
    let side = pick(&SIDE3, p.ints[0]).1;
    let a = &mut p.mats[0];
    let (mut m, mut n, mut lda) = (dim(a.nrows()), dim(a.ncols()), ld(a));
    unsafe { ffi::ma02bd_(&side, &mut m, &mut n, a.as_ptr_mut(), &mut lda, 1) };
    Status::Ok
}

// ---- MA02CD: pertranspose central band. mats = [A]; ints = [kl, ku] ----

fn ma02cd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let top = n.saturating_sub(1) as i32;
    Problem {
        mats: vec![random_mat(rng, n, n)],
        ints: vec![rng.random_range(0..=top), rng.random_range(0..=top)],
        ..Default::default()
    }
}

fn ma02cd_rust(p: &mut Problem) -> Status {
    Status::from_result(&ma02::ma02cd(p.ints[0] as usize, p.ints[1] as usize, p.mats[0].as_mut()))
}

fn ma02cd_fortran(p: &mut Problem) -> Status {
    let (mut kl, mut ku) = (p.ints[0], p.ints[1]);
    let a = &mut p.mats[0];
    let (mut n, mut lda) = (dim(a.ncols()), ld(a));
    unsafe { ffi::ma02cd_(&mut n, &mut kl, &mut ku, a.as_ptr_mut(), &mut lda) };
    Status::Ok
}

// ---- MA02DD: pack/unpack a triangle. mats = [A (n x n), AP (n(n+1)/2 x 1)]; ints = [uplo] ----

fn ma02dd_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem {
        mats: vec![random_mat(rng, n, n), random_mat(rng, n * (n + 1) / 2, 1)],
        ints: vec![rng.random_range(0..2)],
        ..Default::default()
    }
}

fn ma02dd_pack_rust(p: &mut Problem) -> Status {
    let uplo = uplo_of(p, 0).0;
    let [a, ap] = &mut p.mats[..] else { unreachable!() };
    let ap = ap.col_as_slice_mut(0);
    Status::from_result(&ma02::ma02dd_pack(uplo, a.as_ref(), ap))
}

fn ma02dd_unpack_rust(p: &mut Problem) -> Status {
    let uplo = uplo_of(p, 0).0;
    let [a, ap] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&ma02::ma02dd_unpack(uplo, ap.col_as_slice(0), a.as_mut()))
}

fn ma02dd_fortran(p: &mut Problem, job: u8) -> Status {
    let uplo = uplo_of(p, 0).1;
    let [a, ap] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut lda) = (dim(a.ncols()), ld(a));
    unsafe { ffi::ma02dd_(&job, &uplo, &mut n, a.as_ptr_mut(), &mut lda, ap.as_ptr_mut(), 1, 1) };
    Status::Ok
}

fn ma02dd_pack_fortran(p: &mut Problem) -> Status {
    ma02dd_fortran(p, b'P')
}

fn ma02dd_unpack_fortran(p: &mut Problem) -> Status {
    ma02dd_fortran(p, b'U')
}

// ---- MA02ED: symmetrise from one triangle. mats = [A]; ints = [uplo] ----

fn ma02ed_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem { mats: vec![random_mat(rng, n, n)], ints: vec![rng.random_range(0..2)], ..Default::default() }
}

fn ma02ed_rust(p: &mut Problem) -> Status {
    let uplo = uplo_of(p, 0).0;
    Status::from_result(&ma02::ma02ed(uplo, p.mats[0].as_mut()))
}

fn ma02ed_fortran(p: &mut Problem) -> Status {
    let uplo = uplo_of(p, 0).1;
    let a = &mut p.mats[0];
    let (mut n, mut lda) = (dim(a.ncols()), ld(a));
    unsafe { ffi::ma02ed_(&uplo, &mut n, a.as_ptr_mut(), &mut lda, 1) };
    Status::Ok
}

// ---- MA02FD: hyperbolic rotation. scalars = [x1, x2, c, s]; ~1 in 8 inputs has |x2| >= |x1| (INFO = 1) ----

fn ma02fd_make(_: usize, rng: &mut SmallRng) -> Problem {
    let x1: f64 = rng.random_range(-10.0..10.0);
    let frac: f64 = rng.random_range(-1.15..1.15);
    Problem { scalars: vec![x1, x1 * frac, 0.0, 0.0], ..Default::default() }
}

fn ma02fd_rust(p: &mut Problem) -> Status {
    let mut x1 = p.scalars[0];
    let r = ma02::ma02fd(&mut x1, p.scalars[1]);
    if let Ok((c, s)) = r {
        p.scalars[0] = x1;
        p.scalars[2] = c;
        p.scalars[3] = s;
    }
    Status::from_result(&r)
}

fn ma02fd_fortran(p: &mut Problem) -> Status {
    let [mut x1, mut x2, mut c, mut s] = p.scalars[..] else { unreachable!() };
    let mut info = 0;
    unsafe { ffi::ma02fd_(&mut x1, &mut x2, &mut c, &mut s, &mut info) };
    if info == 0 {
        p.scalars = vec![x1, x2, c, s];
    }
    Status::from_info(info)
}

// ---- MA02GD: column interchanges. mats = [A]; ints = [k1, k2, incx, ipiv (0-based)...] ----

fn ma02gd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ncols = n.max(1);
    let k1 = rng.random_range(0..ncols);
    let k2 = rng.random_range(k1..ncols);
    let incx: i32 = [1, 2, -1, -2][rng.random_range(0..4)];
    let len = 1 + k2 * incx.unsigned_abs() as usize;
    let mut ints = vec![k1 as i32, k2 as i32, incx];
    ints.extend((0..len).map(|_| rng.random_range(0..ncols as i32)));
    Problem { mats: vec![random_mat(rng, n, ncols)], ints, ..Default::default() }
}

fn ma02gd_rust(p: &mut Problem) -> Status {
    let ipiv: Vec<usize> = p.ints[3..].iter().map(|&i| i as usize).collect();
    let (k1, k2, incx) = (p.ints[0] as usize, p.ints[1] as usize, p.ints[2] as isize);
    Status::from_result(&ma02::ma02gd(p.mats[0].as_mut(), k1, k2, &ipiv, incx))
}

fn ma02gd_fortran(p: &mut Problem) -> Status {
    let mut ipiv: Vec<i32> = p.ints[3..].iter().map(|&i| i + 1).collect();
    let (mut k1, mut k2, mut incx) = (p.ints[0] + 1, p.ints[1] + 1, p.ints[2]);
    let a = &mut p.mats[0];
    let (mut n, mut lda) = (dim(a.nrows()), ld(a));
    unsafe { ffi::ma02gd_(&mut n, a.as_ptr_mut(), &mut lda, &mut k1, &mut k2, ipiv.as_mut_ptr(), &mut incx) };
    Status::Ok
}

// ---- MA02HD: test for diag*I. mats = [A]; scalars = [diag]; ints = [job, result] ----

const PART: [(ma02::Part, u8); 3] = [(ma02::Part::Upper, b'U'), (ma02::Part::Lower, b'L'), (ma02::Part::Full, b'F')];

fn ma02hd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let diag: f64 = rng.random_range(-2.0..2.0);
    let (m, cols) = (n, n + rng.random_range(0..3));
    let mut a = random_mat(rng, m, cols);
    for j in 0..cols {
        for i in 0..m {
            a[(i, j)] = if i == j { diag } else { 0.0 };
        }
    }
    // Perturb one entry half the time, so both outcomes occur.
    if m > 0 && rng.random_bool(0.5) {
        let (i, j) = (rng.random_range(0..m), rng.random_range(0..cols));
        a[(i, j)] += 1.0;
    }
    Problem { mats: vec![a], scalars: vec![diag], ints: vec![rng.random_range(0..3), -1] }
}

fn ma02hd_rust(p: &mut Problem) -> Status {
    p.ints[1] = ma02::ma02hd(pick(&PART, p.ints[0]).0, p.scalars[0], p.mats[0].as_ref()) as i32;
    Status::Ok
}

fn ma02hd_fortran(p: &mut Problem) -> Status {
    let job = pick(&PART, p.ints[0]).1;
    let mut diag = p.scalars[0];
    let a = &mut p.mats[0];
    let (mut m, mut n, mut lda) = (dim(a.nrows()), dim(a.ncols()), ld(a));
    let r = unsafe { ffi::ma02hd_(&job, &mut m, &mut n, &mut diag, a.as_ptr_mut(), &mut lda, 1) };
    p.ints[1] = (r != 0) as i32;
    Status::Ok
}
