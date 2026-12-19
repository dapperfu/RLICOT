//! One adapter per ported routine: build inputs, call Rust, call Fortran.
//!
//! To cover a new routine: write `make`, `rust`, `fortran` functions below and
//! add a `Case` to `ALL`. `tests/coverage.rs` fails until every public
//! routine of `rlicot` is listed here.

use crate::{BENCH_SIZES, Case, Problem, SCALAR_SIZES, Status, dim, ffi, keep_triangle, ld, pick, random_mat};
use rlicot::types::{Diag, Dico, Side, Trans, Uplo};
use faer::Mat;
use rand::Rng;
use rand::rngs::SmallRng;
use rlicot::aux;
use rlicot::m::{ma01, ma02, mb01};

mod g01;
mod g02;
mod g03;
mod g04;
mod g05;
mod g06;
mod g07;
mod g08;
mod g09;
mod g10;
mod g11;
mod g12;
mod g13;
mod g14;
mod g15;
mod g16;
mod g17;
mod g18;
mod g19;
mod g20;
mod g21;
mod g22;
mod g23;
mod g24;
mod g25;
mod p01;
mod p02;
mod p03;
mod p04;
mod p05;
mod p06;
mod p07;
mod p08;
mod p09;
mod p10;
mod p11;
mod p12;
mod p13;
mod p14;
mod p15;
mod p16;
mod p17;
mod p18;
mod p19;
mod p20;
mod p21;
mod p22;
mod p23;
mod p24;
mod p25;
mod p26;
mod p27;
mod p28;
mod p29;
mod p30;
mod p31;
mod p32;
mod p33;
mod p34;
mod p35;
mod p36;
mod p37;
mod p38;
mod p39;
mod p40;

/// Purpose: Every case, from this file and the per-group files `cases/gNN.rs`.
/// Rationale: One file per group lets parallel workers add cases without editing the same file.
/// Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub fn all() -> impl Iterator<Item = &'static Case> {
    const GROUPS: &[&[Case]] = &[ALL, g01::CASES, g02::CASES, g03::CASES, g04::CASES, g05::CASES, g06::CASES, g07::CASES, g08::CASES, g09::CASES, g10::CASES, g11::CASES, g12::CASES, g13::CASES, g14::CASES, g15::CASES, g16::CASES, g17::CASES, g18::CASES, g19::CASES, g20::CASES, g21::CASES, g22::CASES, g23::CASES, g24::CASES, g25::CASES, p01::CASES, p02::CASES, p03::CASES, p04::CASES, p05::CASES, p06::CASES, p07::CASES, p08::CASES, p09::CASES, p10::CASES, p11::CASES, p12::CASES, p13::CASES, p14::CASES, p15::CASES, p16::CASES, p17::CASES, p18::CASES, p19::CASES, p20::CASES, p21::CASES, p22::CASES, p23::CASES, p24::CASES, p25::CASES, p26::CASES, p27::CASES, p28::CASES, p29::CASES, p30::CASES, p31::CASES, p32::CASES, p33::CASES, p34::CASES, p35::CASES, p36::CASES, p37::CASES, p38::CASES, p39::CASES, p40::CASES];
    GROUPS.iter().flat_map(|g| g.iter())
}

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
        illegal: &[mb01td_bad_b],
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
    Case { name: "mb01sd", make: mb01sd_make, rust: mb01sd_rust, fortran: mb01sd_fortran, tol_k: 1.0, ..Case::DEFAULT },
    Case { name: "mb01qd", make: mb01qd_make, rust: mb01qd_rust, fortran: mb01qd_fortran, tol_k: 4.0, ..Case::DEFAULT },
    Case { name: "mb01pd", illegal: &[mb01pd_bad_anrm as fn() -> Problem, mb01pd_bad_nrows], make: mb01pd_make, rust: mb01pd_rust, fortran: mb01pd_fortran, tol_k: 4.0, ..Case::DEFAULT },
    Case { name: "mb01rw", illegal: &[mb01rw_bad_a as fn() -> Problem], make: mb01rw_make, rust: mb01rw_rust, fortran: mb01rw_fortran, clean: mb01rw_clean, ..Case::DEFAULT },
    Case { name: "mb01rx", illegal: &[mb01rx_bad_a as fn() -> Problem], make: mb01rx_make, rust: mb01rx_rust, fortran: mb01rx_fortran, clean: clean_r_triangle, ..Case::DEFAULT },
    Case { name: "mb01ry", illegal: &[mb01ry_bad_h as fn() -> Problem], make: mb01ry_make, rust: mb01ry_rust, fortran: mb01ry_fortran, clean: clean_r_triangle, ..Case::DEFAULT },
    Case { name: "mb01xy", make: mb01xy_make, rust: mb01xy_rust, fortran: mb01xy_fortran, ..Case::DEFAULT },
    Case { name: "mb01yd", illegal: &[mb01yd_bad_l as fn() -> Problem], make: mb01yd_make, rust: mb01yd_rust, fortran: mb01yd_fortran, clean: mb01yd_clean, ..Case::DEFAULT },
    Case { name: "mb01zd", illegal: &[mb01zd_bad_l as fn() -> Problem, mb01zd_bad_t], make: mb01zd_make, rust: mb01zd_rust, fortran: mb01zd_fortran, ..Case::DEFAULT },
    Case { name: "delctg", sizes: SCALAR_SIZES, make: callback_make, rust: delctg_rust, fortran: delctg_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "select", sizes: SCALAR_SIZES, make: callback_make, rust: select_rust, fortran: select_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "mb01ud", illegal: &[mb01ud_bad_h as fn() -> Problem], make: mb01ud_make, rust: mb01ud_rust, fortran: mb01ud_fortran, ..Case::DEFAULT },
    Case { name: "mb01uw", illegal: &[mb01ud_bad_h as fn() -> Problem], make: mb01ud_make, rust: mb01uw_rust, fortran: mb01uw_fortran, clean: mb01uw_clean, ..Case::DEFAULT },
    Case { name: "mb01ru", illegal: &[mb01ru_bad_a as fn() -> Problem], make: mb01ru_make, rust: mb01ru_rust, fortran: mb01ru_fortran, clean: mb01ru_clean, ..Case::DEFAULT },
    Case { name: "mb01rd", illegal: &[mb01ru_bad_a as fn() -> Problem], make: mb01ru_make, rust: mb01rd_rust, fortran: mb01rd_fortran, clean: mb01ru_clean, ..Case::DEFAULT },
    Case { name: "mb01xd", make: mb01xy_make, rust: mb01xd_rust, fortran: mb01xd_fortran, ..Case::DEFAULT },
    Case { name: "mb01wd", illegal: &[mb01wd_bad_a as fn() -> Problem], make: mb01wd_make, rust: mb01wd_rust, fortran: mb01wd_fortran, clean: mb01wd_clean, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "mb01vd", illegal: &[mb01vd_bad_c as fn() -> Problem], sizes: KRON_SIZES, make: mb01vd_make, rust: mb01vd_rust, fortran: mb01vd_fortran, ..Case::DEFAULT },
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

// ---- MB01SD: row/column scaling. mats = [A (m x n), R (m x 1), C (n x 1)]; ints = [job] ----

const SCALE_JOB: [(mb01::ScaleJob, u8); 4] = [
    (mb01::ScaleJob::Columns, b'C'),
    (mb01::ScaleJob::Rows, b'R'),
    (mb01::ScaleJob::Both, b'B'),
    (mb01::ScaleJob::None, b'N'),
];

fn mb01sd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n + 3;
    Problem {
        mats: vec![random_mat(rng, m, n), random_mat(rng, m, 1), random_mat(rng, n, 1)],
        ints: vec![rng.random_range(0..4)],
        ..Default::default()
    }
}

fn mb01sd_rust(p: &mut Problem) -> Status {
    let job = pick(&SCALE_JOB, p.ints[0]).0;
    let [a, r, c] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&mb01::mb01sd(job, a.as_mut(), r.col_as_slice(0), c.col_as_slice(0)))
}

fn mb01sd_fortran(p: &mut Problem) -> Status {
    let job = pick(&SCALE_JOB, p.ints[0]).1;
    let [a, r, c] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n, mut lda) = (dim(a.nrows()), dim(a.ncols()), ld(a));
    unsafe { ffi::mb01sd_(&job, &mut m, &mut n, a.as_ptr_mut(), &mut lda, r.as_ptr_mut(), c.as_ptr_mut(), 1) };
    Status::Ok
}

// ---- MB01QD / MB01PD shared: matrix type and diagonal block sizes ----
// ints = [type, mode, nrows...]; scalars = [cfrom, cto] (QD) or [anrm] (PD).

const MAT_TYPE: [(mb01::MatType, u8); 4] = [
    (mb01::MatType::General, b'G'),
    (mb01::MatType::Lower, b'L'),
    (mb01::MatType::Upper, b'U'),
    (mb01::MatType::Hessenberg, b'H'),
];

/// Random partition of `total` into block sizes, or empty (not blocked) half the time.
fn random_blocks(rng: &mut SmallRng, total: usize) -> Vec<i32> {
    let mut out = Vec::new();
    if rng.random_bool(0.5) {
        let mut left = total;
        while left > 0 {
            let b = rng.random_range(1..=left.min(3));
            out.push(b as i32);
            left -= b;
        }
    }
    out
}

/// A power of ten in 1e-300..1e300, so the over/underflow-safe paths are exercised.
fn extreme(rng: &mut SmallRng) -> f64 {
    10f64.powi(rng.random_range(-300..=300)) * rng.random_range(0.5..2.0)
}

fn mb01q_make(n: usize, rng: &mut SmallRng, scalars: Vec<f64>) -> Problem {
    let m = n + n / 3;
    let mut ints = vec![rng.random_range(0..4), rng.random_range(0..2)];
    ints.extend(random_blocks(rng, m.min(n)));
    Problem { mats: vec![random_mat(rng, m, n)], scalars, ints }
}

fn blocks_of(p: &Problem) -> Vec<usize> {
    p.ints[2..].iter().map(|&b| b as usize).collect()
}

fn mb01qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let s = vec![extreme(rng), extreme(rng)];
    mb01q_make(n, rng, s)
}

fn mb01qd_rust(p: &mut Problem) -> Status {
    let ty = pick(&MAT_TYPE, p.ints[0]).0;
    let nrows = blocks_of(p);
    mb01::mb01qd(ty, p.scalars[0], p.scalars[1], &nrows, p.mats[0].as_mut());
    Status::Ok
}

fn mb01qd_fortran(p: &mut Problem) -> Status {
    let ty = pick(&MAT_TYPE, p.ints[0]).1;
    let mut nrows: Vec<i32> = p.ints[2..].to_vec();
    let (mut cfrom, mut cto) = (p.scalars[0], p.scalars[1]);
    let a = &mut p.mats[0];
    let (mut m, mut n, mut lda, mut nbl, mut info) = (dim(a.nrows()), dim(a.ncols()), ld(a), dim(nrows.len()), 0);
    let (mut kl, mut ku) = (0, 0);
    unsafe {
        ffi::mb01qd_(&ty, &mut m, &mut n, &mut kl, &mut ku, &mut cfrom, &mut cto, &mut nbl,
            nrows.as_mut_ptr(), a.as_ptr_mut(), &mut lda, &mut info, 1);
    }
    Status::from_info(info)
}

const SCALE_DIR: [(mb01::ScaleDir, u8); 2] = [(mb01::ScaleDir::Scale, b'S'), (mb01::ScaleDir::Undo, b'U')];

fn mb01pd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let s = vec![extreme(rng)];
    mb01q_make(n, rng, s)
}

fn mb01pd_rust(p: &mut Problem) -> Status {
    let ty = pick(&MAT_TYPE, p.ints[0]).0;
    let dir = pick(&SCALE_DIR, p.ints[1]).0;
    let nrows = blocks_of(p);
    Status::from_result(&mb01::mb01pd(dir, ty, p.scalars[0], &nrows, p.mats[0].as_mut()))
}

fn mb01pd_fortran(p: &mut Problem) -> Status {
    let ty = pick(&MAT_TYPE, p.ints[0]).1;
    let dir = pick(&SCALE_DIR, p.ints[1]).1;
    let mut nrows: Vec<i32> = p.ints[2..].to_vec();
    let mut anrm = p.scalars[0];
    let a = &mut p.mats[0];
    let (mut m, mut n, mut lda, mut nbl, mut info) = (dim(a.nrows()), dim(a.ncols()), ld(a), dim(nrows.len()), 0);
    let (mut kl, mut ku) = (0, 0);
    unsafe {
        ffi::mb01pd_(&dir, &ty, &mut m, &mut n, &mut kl, &mut ku, &mut anrm, &mut nbl,
            nrows.as_mut_ptr(), a.as_ptr_mut(), &mut lda, &mut info, 1, 1);
    }
    Status::from_info(info)
}

// ---- MB01 product routines: shared mode tables and helpers ----
// Convention for these cases: ints[0..] are mode indices as listed per routine,
// scalars = [alpha, beta], mats[0] is the output matrix.

const SIDE2: [(Side, u8); 2] = [(Side::Left, b'L'), (Side::Right, b'R')];
const TRANS: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];
const DIAG: [(Diag, u8); 2] = [(Diag::NonUnit, b'N'), (Diag::Unit, b'U')];

/// A scalar coefficient that is exactly zero ~15% of the time, to hit the alpha/beta = 0 shortcuts.
fn coef(rng: &mut SmallRng) -> f64 {
    if rng.random_bool(0.15) { 0.0 } else { rng.random_range(-2.0..2.0) }
}

fn modes(rng: &mut SmallRng, counts: &[i32]) -> Vec<i32> {
    counts.iter().map(|&c| rng.random_range(0..c)).collect()
}

fn mats_of(p: &mut Problem) -> &mut [Mat<f64>] {
    &mut p.mats[..]
}

/// Only the `uplo` triangle of R (mats[0]) is defined; uplo index is ints[1].
fn clean_r_triangle(p: &mut Problem) {
    let upper = p.ints[1] == 0;
    keep_triangle(&mut p.mats[0], upper);
}

// ---- MB01RW: A := op(Z) A op(Z)^T. mats = [A (s x s, s = max(m,n)), Z]; ints = [uplo, trans, m] ----

fn mb01rw_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let m = if rng.random_bool(0.5) { n + 1 } else { n.saturating_sub(1) };
    let s = m.max(n);
    let z = if ints[1] == 0 { random_mat(rng, m, n) } else { random_mat(rng, n, m) };
    Problem { mats: vec![random_mat(rng, s, s), z], ints: vec![ints[0], ints[1], m as i32], ..Default::default() }
}

fn mb01rw_rust(p: &mut Problem) -> Status {
    let (uplo, trans) = (pick(&UPLO, p.ints[0]).0, pick(&TRANS, p.ints[1]).0);
    let [a, z] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb01::mb01rw(uplo, trans, a.as_mut(), z.as_ref()))
}

fn mb01rw_fortran(p: &mut Problem) -> Status {
    let (uplo, trans) = (pick(&UPLO, p.ints[0]).1, pick(&TRANS, p.ints[1]).1);
    let mut m = p.ints[2];
    let [a, z] = mats_of(p) else { unreachable!() };
    let mut n = dim(if trans == b'N' { z.ncols() } else { z.nrows() });
    let (mut lda, mut ldz, mut info) = (ld(a), ld(z), 0);
    let mut dwork = vec![0.0; n.max(1) as usize];
    unsafe {
        ffi::mb01rw_(&uplo, &trans, &mut m, &mut n, a.as_ptr_mut(), &mut lda, z.as_ptr_mut(), &mut ldz,
            dwork.as_mut_ptr(), &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// Output is the `uplo` triangle of the leading m x m block of A.
fn mb01rw_clean(p: &mut Problem) {
    let (upper, m) = (p.ints[0] == 0, p.ints[2] as usize);
    let a = &mut p.mats[0];
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if i >= m || j >= m {
                a[(i, j)] = 0.0;
            }
        }
    }
    keep_triangle(a, upper);
    p.mats.truncate(1);
}

// ---- MB01RX: triangle of alpha R + beta op(A) B or B op(A). mats = [R (m x m), A, B]; ints = [side, uplo, trans] ----

fn mb01rx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2, 2]);
    let (m, k) = (n, n / 2 + 1);
    // op(A) is m x k with B k x m (Left), or k x m with B m x k (Right).
    let (op_r, op_c) = if ints[0] == 0 { (m, k) } else { (k, m) };
    let a = if ints[2] == 0 { random_mat(rng, op_r, op_c) } else { random_mat(rng, op_c, op_r) };
    let b = if ints[0] == 0 { random_mat(rng, k, m) } else { random_mat(rng, m, k) };
    Problem { mats: vec![random_mat(rng, m, m), a, b], scalars: vec![coef(rng), coef(rng)], ints }
}

fn mb01rx_rust(p: &mut Problem) -> Status {
    let (side, uplo, trans) = (pick(&SIDE2, p.ints[0]).0, pick(&UPLO, p.ints[1]).0, pick(&TRANS, p.ints[2]).0);
    let (alpha, beta) = (p.scalars[0], p.scalars[1]);
    let [r, a, b] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb01::mb01rx(side, uplo, trans, alpha, beta, r.as_mut(), a.as_ref(), b.as_ref()))
}

fn mb01rx_fortran(p: &mut Problem) -> Status {
    let (side, uplo, trans) = (pick(&SIDE2, p.ints[0]).1, pick(&UPLO, p.ints[1]).1, pick(&TRANS, p.ints[2]).1);
    let (mut alpha, mut beta) = (p.scalars[0], p.scalars[1]);
    let [r, a, b] = mats_of(p) else { unreachable!() };
    let mut m = dim(r.nrows());
    let mut n = dim(if side == b'L' { b.nrows() } else { b.ncols() });
    let (mut ldr, mut lda, mut ldb, mut info) = (ld(r), ld(a), ld(b), 0);
    unsafe {
        ffi::mb01rx_(&side, &uplo, &trans, &mut m, &mut n, &mut alpha, &mut beta, r.as_ptr_mut(), &mut ldr,
            a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, &mut info, 1, 1, 1);
    }
    Status::from_info(info)
}

// ---- MB01RY: as MB01RX with Hessenberg H, all m x m. mats = [R, H, B]; ints = [side, uplo, trans] ----

fn mb01ry_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2, 2]);
    let mats = vec![random_mat(rng, n, n), random_mat(rng, n, n), random_mat(rng, n, n)];
    Problem { mats, scalars: vec![coef(rng), coef(rng)], ints }
}

fn mb01ry_rust(p: &mut Problem) -> Status {
    let (side, uplo, trans) = (pick(&SIDE2, p.ints[0]).0, pick(&UPLO, p.ints[1]).0, pick(&TRANS, p.ints[2]).0);
    let (alpha, beta) = (p.scalars[0], p.scalars[1]);
    let [r, h, b] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb01::mb01ry(side, uplo, trans, alpha, beta, r.as_mut(), h.as_ref(), b.as_ref()))
}

fn mb01ry_fortran(p: &mut Problem) -> Status {
    let (side, uplo, trans) = (pick(&SIDE2, p.ints[0]).1, pick(&UPLO, p.ints[1]).1, pick(&TRANS, p.ints[2]).1);
    let (mut alpha, mut beta) = (p.scalars[0], p.scalars[1]);
    let [r, h, b] = mats_of(p) else { unreachable!() };
    let (mut m, mut ldr, mut ldh, mut ldb, mut info) = (dim(r.nrows()), ld(r), ld(h), ld(b), 0);
    let mut dwork = vec![0.0; r.nrows().max(1)];
    unsafe {
        ffi::mb01ry_(&side, &uplo, &trans, &mut m, &mut alpha, &mut beta, r.as_ptr_mut(), &mut ldr,
            h.as_ptr_mut(), &mut ldh, b.as_ptr_mut(), &mut ldb, dwork.as_mut_ptr(), &mut info, 1, 1, 1);
    }
    Status::from_info(info)
}

// ---- MB01XY: U^T U or L L^T in place. mats = [A]; ints = [uplo] ----

fn mb01xy_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem { mats: vec![random_mat(rng, n, n)], ints: modes(rng, &[2]), ..Default::default() }
}

fn mb01xy_rust(p: &mut Problem) -> Status {
    let uplo = pick(&UPLO, p.ints[0]).0;
    Status::from_result(&mb01::mb01xy(uplo, p.mats[0].as_mut()))
}

fn mb01x_fortran(p: &mut Problem, f: unsafe extern "C" fn(*const u8, *mut i32, *mut f64, *mut i32, *mut i32, usize)) -> Status {
    let uplo = pick(&UPLO, p.ints[0]).1;
    let a = &mut p.mats[0];
    let (mut n, mut lda, mut info) = (dim(a.nrows()), ld(a), 0);
    unsafe { f(&uplo, &mut n, a.as_ptr_mut(), &mut lda, &mut info, 1) };
    Status::from_info(info)
}

fn mb01xy_fortran(p: &mut Problem) -> Status {
    mb01x_fortran(p, ffi::mb01xy_)
}

// ---- MB01YD: banded SYRK on the uplo triangle of C. mats = [C (n x n), A]; ints = [uplo, trans, l] ----

fn mb01yd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2]);
    let k = n / 2 + 1;
    // op(A) is n x k.
    let a = if ints[1] == 0 { random_mat(rng, n, k) } else { random_mat(rng, k, n) };
    // l bound: rows of A - 1 (Upper), columns of A - 1 (Lower).
    let bound = if ints[0] == 0 { a.nrows() } else { a.ncols() }.saturating_sub(1);
    let l = rng.random_range(0..=bound);
    ints.push(l as i32);
    let mut a = a;
    /*
     * Purpose: Make A exactly zero outside its l-band.
     * Rationale: Fortran MB01YD (TRANS = 'T', UPLO = 'U') sums MIN(J+L,K) rows of column I < J,
     * reading entries its documentation calls unreferenced and assumed zero; random values there
     * give a spurious mismatch. The Rust port honours the documented contract.
     * Reference: slicot/src/MB01YD.f, loop 70
     * Reference: Req: SRS-VERIF-001, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
     */
    let big = a.nrows().max(a.ncols());
    if ints[0] == 0 { crate::keep_band(&mut a, l, big) } else { crate::keep_band(&mut a, big, l) }
    Problem { mats: vec![random_mat(rng, n, n), a], scalars: vec![coef(rng), coef(rng)], ints }
}

fn mb01yd_rust(p: &mut Problem) -> Status {
    let (uplo, trans, l) = (pick(&UPLO, p.ints[0]).0, pick(&TRANS, p.ints[1]).0, p.ints[2] as usize);
    let (alpha, beta) = (p.scalars[0], p.scalars[1]);
    let [c, a] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb01::mb01yd(uplo, trans, l, alpha, beta, a.as_ref(), c.as_mut()))
}

fn mb01yd_fortran(p: &mut Problem) -> Status {
    let (uplo, trans, mut l) = (pick(&UPLO, p.ints[0]).1, pick(&TRANS, p.ints[1]).1, p.ints[2]);
    let (mut alpha, mut beta) = (p.scalars[0], p.scalars[1]);
    let [c, a] = mats_of(p) else { unreachable!() };
    let mut n = dim(c.nrows());
    let mut k = dim(if trans == b'N' { a.ncols() } else { a.nrows() });
    let (mut lda, mut ldc, mut info) = (ld(a), ld(c), 0);
    unsafe {
        ffi::mb01yd_(&uplo, &trans, &mut n, &mut k, &mut l, &mut alpha, &mut beta, a.as_ptr_mut(), &mut lda,
            c.as_ptr_mut(), &mut ldc, &mut info, 1, 1);
    }
    Status::from_info(info)
}

fn mb01yd_clean(p: &mut Problem) {
    keep_triangle(&mut p.mats[0], p.ints[0] == 0);
}

// ---- MB01ZD: H := alpha op(T) H or alpha H op(T). mats = [H (m x n), T]; ints = [side, uplo, trans, diag, l] ----

fn mb01zd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2, 2, 2]);
    let (m, cols) = (n, n + n / 3);
    let upper = ints[1] == 0;
    let bound = if upper { m } else { cols }.saturating_sub(1);
    let l = rng.random_range(0..=bound);
    ints.push(l as i32);
    // H is zero beyond its l sub- (Upper) or superdiagonals (Lower), as the routine assumes.
    let mut h = random_mat(rng, m, cols);
    let big = m.max(cols);
    if upper { crate::keep_band(&mut h, l, big) } else { crate::keep_band(&mut h, big, l) }
    let tn = if ints[0] == 0 { m } else { cols };
    let mut t = random_mat(rng, tn, tn);
    keep_triangle(&mut t, upper);
    Problem { mats: vec![h, t], scalars: vec![coef(rng)], ints }
}

fn mb01zd_rust(p: &mut Problem) -> Status {
    let (side, uplo) = (pick(&SIDE2, p.ints[0]).0, pick(&UPLO, p.ints[1]).0);
    let (trans, diag, l) = (pick(&TRANS, p.ints[2]).0, pick(&DIAG, p.ints[3]).0, p.ints[4] as usize);
    let alpha = p.scalars[0];
    let [h, t] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb01::mb01zd(side, uplo, trans, diag, l, alpha, t.as_ref(), h.as_mut()))
}

fn mb01zd_fortran(p: &mut Problem) -> Status {
    let (side, uplo) = (pick(&SIDE2, p.ints[0]).1, pick(&UPLO, p.ints[1]).1);
    let (trans, diag, mut l) = (pick(&TRANS, p.ints[2]).1, pick(&DIAG, p.ints[3]).1, p.ints[4]);
    let mut alpha = p.scalars[0];
    let [h, t] = mats_of(p) else { unreachable!() };
    let (mut m, mut n, mut ldt, mut ldh, mut info) = (dim(h.nrows()), dim(h.ncols()), ld(t), ld(h), 0);
    unsafe {
        ffi::mb01zd_(&side, &uplo, &trans, &diag, &mut m, &mut n, &mut l, &mut alpha, t.as_ptr_mut(), &mut ldt,
            h.as_ptr_mut(), &mut ldh, &mut info, 1, 1, 1, 1);
    }
    Status::from_info(info)
}

// ---- MB01UD / MB01UW: alpha op(H) A or alpha A op(H), H Hessenberg.
// mats = [A (m x n), H, B (m x n, UD output)]; ints = [side, trans] ----

fn mb01ud_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let (m, cols) = (n, n / 2 + 1);
    let hn = if ints[0] == 0 { m } else { cols };
    let mats = vec![random_mat(rng, m, cols), random_mat(rng, hn, hn), random_mat(rng, m, cols)];
    Problem { mats, scalars: vec![coef(rng)], ints }
}

fn mb01ud_rust(p: &mut Problem) -> Status {
    let (side, trans, alpha) = (pick(&SIDE2, p.ints[0]).0, pick(&TRANS, p.ints[1]).0, p.scalars[0]);
    let [a, h, b] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb01::mb01ud(side, trans, alpha, h.as_ref(), a.as_ref(), b.as_mut()))
}

fn mb01ud_fortran(p: &mut Problem) -> Status {
    let (side, trans, mut alpha) = (pick(&SIDE2, p.ints[0]).1, pick(&TRANS, p.ints[1]).1, p.scalars[0]);
    let [a, h, b] = mats_of(p) else { unreachable!() };
    let (mut m, mut n, mut ldh, mut lda, mut ldb, mut info) = (dim(a.nrows()), dim(a.ncols()), ld(h), ld(a), ld(b), 0);
    unsafe {
        ffi::mb01ud_(&side, &trans, &mut m, &mut n, &mut alpha, h.as_ptr_mut(), &mut ldh, a.as_ptr_mut(), &mut lda,
            b.as_ptr_mut(), &mut ldb, &mut info, 1, 1);
    }
    Status::from_info(info)
}

fn mb01uw_rust(p: &mut Problem) -> Status {
    let (side, trans, alpha) = (pick(&SIDE2, p.ints[0]).0, pick(&TRANS, p.ints[1]).0, p.scalars[0]);
    let [a, h, _] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb01::mb01uw(side, trans, alpha, h.as_ref(), a.as_mut()))
}

fn mb01uw_fortran(p: &mut Problem) -> Status {
    let (side, trans, mut alpha) = (pick(&SIDE2, p.ints[0]).1, pick(&TRANS, p.ints[1]).1, p.scalars[0]);
    let [a, h, _] = mats_of(p) else { unreachable!() };
    let (mut m, mut n, mut ldh, mut lda, mut info) = (dim(a.nrows()), dim(a.ncols()), ld(h), ld(a), 0);
    let mut dwork = vec![0.0; (a.nrows() * a.ncols()).max(1)];
    let mut ldwork = dim(dwork.len());
    unsafe {
        ffi::mb01uw_(&side, &trans, &mut m, &mut n, &mut alpha, h.as_ptr_mut(), &mut ldh, a.as_ptr_mut(), &mut lda,
            dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// MB01UW's output is A; the third matrix belongs to MB01UD.
fn mb01uw_clean(p: &mut Problem) {
    p.mats.truncate(1);
}

// ---- MB01RU / MB01RD: alpha R + beta op(A) X op(A)^T on the uplo triangle.
// mats = [R (m x m), A, X (n x n)]; ints = [uplo, trans] ----

fn mb01ru_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let (m, k) = (n, n / 2 + 1);
    let a = if ints[1] == 0 { random_mat(rng, m, k) } else { random_mat(rng, k, m) };
    let mats = vec![random_mat(rng, m, m), a, random_mat(rng, k, k)];
    Problem { mats, scalars: vec![coef(rng), coef(rng)], ints }
}

fn mb01ru_rust(p: &mut Problem) -> Status {
    let (uplo, trans) = (pick(&UPLO, p.ints[0]).0, pick(&TRANS, p.ints[1]).0);
    let (alpha, beta) = (p.scalars[0], p.scalars[1]);
    let [r, a, x] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb01::mb01ru(uplo, trans, alpha, beta, r.as_mut(), a.as_ref(), x.as_ref()))
}

fn mb01rd_rust(p: &mut Problem) -> Status {
    let (uplo, trans) = (pick(&UPLO, p.ints[0]).0, pick(&TRANS, p.ints[1]).0);
    let (alpha, beta) = (p.scalars[0], p.scalars[1]);
    let [r, a, x] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb01::mb01rd(uplo, trans, alpha, beta, r.as_mut(), a.as_ref(), x.as_ref()))
}

type Mb01RuFn = unsafe extern "C" fn(
    *const u8, *const u8, *mut i32, *mut i32, *mut f64, *mut f64, *mut f64, *mut i32, *mut f64, *mut i32,
    *mut f64, *mut i32, *mut f64, *mut i32, *mut i32, usize, usize,
);

fn mb01ru_call(p: &mut Problem, f: Mb01RuFn) -> Status {
    let (uplo, trans) = (pick(&UPLO, p.ints[0]).1, pick(&TRANS, p.ints[1]).1);
    let (mut alpha, mut beta) = (p.scalars[0], p.scalars[1]);
    let [r, a, x] = mats_of(p) else { unreachable!() };
    let (mut m, mut n) = (dim(r.nrows()), dim(x.nrows()));
    let (mut ldr, mut lda, mut ldx, mut info) = (ld(r), ld(a), ld(x), 0);
    let mut dwork = vec![0.0; (r.nrows() * x.nrows()).max(1)];
    let mut ldwork = dim(dwork.len());
    unsafe {
        f(&uplo, &trans, &mut m, &mut n, &mut alpha, &mut beta, r.as_ptr_mut(), &mut ldr, a.as_ptr_mut(), &mut lda,
            x.as_ptr_mut(), &mut ldx, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    Status::from_info(info)
}

fn mb01ru_fortran(p: &mut Problem) -> Status {
    mb01ru_call(p, ffi::mb01ru_)
}

fn mb01rd_fortran(p: &mut Problem) -> Status {
    mb01ru_call(p, ffi::mb01rd_)
}

/// Only R's uplo triangle is the output; Fortran MB01RD also halves X's diagonal, which the Rust port does not.
fn mb01ru_clean(p: &mut Problem) {
    p.mats.truncate(1);
    keep_triangle(&mut p.mats[0], p.ints[0] == 0);
}

// ---- MB01XD: blocked MB01XY ----

fn mb01xd_rust(p: &mut Problem) -> Status {
    let uplo = pick(&UPLO, p.ints[0]).0;
    Status::from_result(&mb01::mb01xd(uplo, p.mats[0].as_mut()))
}

fn mb01xd_fortran(p: &mut Problem) -> Status {
    mb01x_fortran(p, ffi::mb01xd_)
}

// ---- MB01WD: Lyapunov/Stein residual-type update. mats = [R, A, T] (n x n); ints = [dico, uplo, trans, hess] ----

const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];

fn mb01wd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2, 2, 2]);
    let upper = ints[1] == 0;
    let mut a = random_mat(rng, n, n);
    if ints[3] == 1 {
        // Hessenberg: zero beyond the first sub- (Upper) or superdiagonal (Lower).
        if upper { crate::keep_band(&mut a, 1, n) } else { crate::keep_band(&mut a, n, 1) }
    }
    let mut t = random_mat(rng, n, n);
    keep_triangle(&mut t, upper);
    Problem { mats: vec![random_mat(rng, n, n), a, t], scalars: vec![coef(rng), coef(rng)], ints }
}

fn mb01wd_rust(p: &mut Problem) -> Status {
    let (dico, uplo, trans) = (pick(&DICO, p.ints[0]).0, pick(&UPLO, p.ints[1]).0, pick(&TRANS, p.ints[2]).0);
    let hess = p.ints[3] == 1;
    let (alpha, beta) = (p.scalars[0], p.scalars[1]);
    let [r, a, t] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb01::mb01wd(dico, uplo, trans, hess, alpha, beta, r.as_mut(), a.as_mut(), t.as_ref()))
}

fn mb01wd_fortran(p: &mut Problem) -> Status {
    let (dico, uplo, trans) = (pick(&DICO, p.ints[0]).1, pick(&UPLO, p.ints[1]).1, pick(&TRANS, p.ints[2]).1);
    let hess = if p.ints[3] == 1 { b'H' } else { b'F' };
    let (mut alpha, mut beta) = (p.scalars[0], p.scalars[1]);
    let [r, a, t] = mats_of(p) else { unreachable!() };
    let (mut n, mut ldr, mut lda, mut ldt, mut info) = (dim(r.nrows()), ld(r), ld(a), ld(t), 0);
    unsafe {
        ffi::mb01wd_(&dico, &uplo, &trans, &hess, &mut n, &mut alpha, &mut beta, r.as_ptr_mut(), &mut ldr,
            a.as_ptr_mut(), &mut lda, t.as_ptr_mut(), &mut ldt, &mut info, 1, 1, 1, 1);
    }
    Status::from_info(info)
}

/// R is defined on its uplo triangle; A's exit value is unspecified when alpha = 0.
fn mb01wd_clean(p: &mut Problem) {
    keep_triangle(&mut p.mats[0], p.ints[1] == 0);
    if p.scalars[0] == 0.0 {
        p.mats.truncate(1);
    } else {
        p.mats.truncate(2);
    }
}

// ---- MB01VD: Kronecker product alpha op(A) (x) op(B) + beta C.
// mats = [C, A, B]; ints = [trana, tranb, mc, nc (outputs)] ----

/// op(A), op(B) are about d x d, so C is about d^2 x d^2.
const KRON_SIZES: &[usize] = &[2, 4, 8, 16];

fn mb01vd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2]);
    let d = n.min(12);
    let (ma, na, mb, nb) = (d, d / 2 + 1, d / 2 + 1, d);
    let a = if ints[0] == 0 { random_mat(rng, ma, na) } else { random_mat(rng, na, ma) };
    let b = if ints[1] == 0 { random_mat(rng, mb, nb) } else { random_mat(rng, nb, mb) };
    ints.extend([-1, -1]);
    Problem { mats: vec![random_mat(rng, ma * mb, na * nb), a, b], scalars: vec![coef(rng), coef(rng)], ints }
}

fn mb01vd_rust(p: &mut Problem) -> Status {
    let (ta, tb) = (pick(&TRANS, p.ints[0]).0, pick(&TRANS, p.ints[1]).0);
    let (alpha, beta) = (p.scalars[0], p.scalars[1]);
    let [c, a, b] = mats_of(p) else { unreachable!() };
    let r = mb01::mb01vd(ta, tb, alpha, beta, a.as_ref(), b.as_ref(), c.as_mut());
    if let Ok((mc, nc)) = r {
        p.ints[2] = mc as i32;
        p.ints[3] = nc as i32;
    }
    Status::from_result(&r)
}

fn mb01vd_fortran(p: &mut Problem) -> Status {
    let (ta, tb) = (pick(&TRANS, p.ints[0]).1, pick(&TRANS, p.ints[1]).1);
    let (mut alpha, mut beta) = (p.scalars[0], p.scalars[1]);
    let [c, a, b] = mats_of(p) else { unreachable!() };
    let (mut ma, mut na) = if ta == b'N' { (dim(a.nrows()), dim(a.ncols())) } else { (dim(a.ncols()), dim(a.nrows())) };
    let (mut mb, mut nb) = if tb == b'N' { (dim(b.nrows()), dim(b.ncols())) } else { (dim(b.ncols()), dim(b.nrows())) };
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(b), ld(c));
    let (mut mc, mut nc, mut info) = (0, 0, 0);
    unsafe {
        ffi::mb01vd_(&ta, &tb, &mut ma, &mut na, &mut mb, &mut nb, &mut alpha, &mut beta, a.as_ptr_mut(), &mut lda,
            b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, &mut mc, &mut nc, &mut info, 1, 1);
    }
    if info == 0 {
        p.ints[2] = mc;
        p.ints[3] = nc;
    }
    Status::from_info(info)
}

// ---- Illegal-argument inputs ----
// Each must be rejected by both sides: Rust with IllegalArgument, Fortran with INFO < 0.
// Shape errors reach Fortran only as a too-small leading dimension, and faer pads
// column strides to multiples of 8, so a short operand has 8 rows where 9 are needed.

const BAD_N: usize = 9;
const SHORT: usize = 8;

fn ones(r: usize, c: usize) -> Mat<f64> {
    Mat::from_fn(r, c, |_, _| 1.0)
}

/// Purpose: An MB01TD input whose B is too small for A.
/// Rationale: Rust checks B's shape; Fortran sees LDB = 8 < N = 9 (INFO = -5).
/// Reference: Req: SRS-VERIF-001, plans/20261218_172025_fortran-comparison-and-benchmark-harness.md
fn mb01td_bad_b() -> Problem {
    let mut a = ones(BAD_N, BAD_N);
    keep_triangle(&mut a, true);
    Problem { mats: vec![a, ones(SHORT, SHORT)], ..Default::default() }
}

/// Negative norm: Rust "ANRM", Fortran INFO = -7.
fn mb01pd_bad_anrm() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N)], scalars: vec![-1.0], ints: vec![0, 0] }
}

/// Block sizes summing to 8 instead of min(m, n) = 9: Rust "NROWS", Fortran INFO = -9.
fn mb01pd_bad_nrows() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N)], scalars: vec![1.0], ints: vec![0, 0, 4, 4] }
}

/// op(A) = A must be 9 x 5 but has 8 rows: Rust "A", Fortran LDA < M (INFO = -10).
fn mb01ru_bad_a() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 5), ones(5, 5)],
        scalars: vec![1.0, 1.0],
        ints: vec![0, 0],
    }
}

/// A must be max(m, n) = 9 square but is 8 x 8: Rust "A", Fortran LDA < MAX(M, N) (INFO = -6).
fn mb01rw_bad_a() -> Problem {
    Problem { mats: vec![ones(SHORT, SHORT), ones(BAD_N, 5)], ints: vec![0, 0, BAD_N as i32], ..Default::default() }
}

/// Left, no transpose: op(A) must be 9 x 5 but has 8 rows: Rust "A/B", Fortran LDA < M (INFO = -11).
fn mb01rx_bad_a() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 5), ones(5, BAD_N)],
        scalars: vec![1.0, 1.0],
        ints: vec![0, 0, 0],
    }
}

/// H must be 9 x 9 but is 8 x 8: Rust "H", Fortran LDH < M (INFO = -10).
fn mb01ry_bad_h() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, BAD_N), ones(SHORT, SHORT), ones(BAD_N, BAD_N)],
        scalars: vec![1.0, 1.0],
        ints: vec![0, 0, 0],
    }
}

/// L far beyond the band limit: Rust "L", Fortran INFO = -5.
fn mb01yd_bad_l() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, 5)],
        scalars: vec![1.0, 1.0],
        ints: vec![0, 0, 50],
    }
}

/// L far beyond the band limit: Rust "L", Fortran INFO = -7.
fn mb01zd_bad_l() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, BAD_N)], scalars: vec![1.0], ints: vec![0, 0, 0, 0, 50] }
}

/// Left side: T must be 9 x 9 but is 8 x 8: Rust "T", Fortran LDT < M (INFO = -10).
fn mb01zd_bad_t() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, SHORT)], scalars: vec![1.0], ints: vec![0, 0, 0, 0, 0] }
}

/// Left side: H must be 9 x 9 but is 8 x 8: Rust "H", Fortran LDH < M (INFO = -7). Shared by MB01UD and MB01UW.
fn mb01ud_bad_h() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, 5), ones(SHORT, SHORT), ones(BAD_N, 5)],
        scalars: vec![1.0],
        ints: vec![0, 0],
    }
}

/// op(A), op(B) are 3 x 3, so C must have 9 rows but has 8: Rust "C", Fortran LDC < MC (INFO = -14).
fn mb01vd_bad_c() -> Problem {
    Problem {
        mats: vec![ones(SHORT, BAD_N), ones(3, 3), ones(3, 3)],
        scalars: vec![1.0, 1.0],
        ints: vec![0, 0, -1, -1],
    }
}

/// A must be 9 x 9 but is 8 x 8: Rust "A", Fortran LDA < N (INFO = -11).
fn mb01wd_bad_a() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, BAD_N), ones(SHORT, SHORT), ones(BAD_N, BAD_N)],
        scalars: vec![1.0, 1.0],
        ints: vec![0, 0, 0, 0],
    }
}

// ---- DELCTG / SELECT: default eigenvalue-selection callbacks. scalars = [p1, p2, p3]; ints = [result] ----

fn callback_make(_: usize, rng: &mut SmallRng) -> Problem {
    let scalars = (0..3).map(|_| rng.random_range(-10.0..10.0)).collect();
    Problem { scalars, ints: vec![-1], ..Default::default() }
}

fn delctg_rust(p: &mut Problem) -> Status {
    p.ints[0] = aux::delctg(p.scalars[0], p.scalars[1], p.scalars[2]) as i32;
    Status::Ok
}

fn delctg_fortran(p: &mut Problem) -> Status {
    let [mut a, mut b, mut c] = p.scalars[..] else { unreachable!() };
    p.ints[0] = (unsafe { ffi::delctg_(&mut a, &mut b, &mut c) } != 0) as i32;
    Status::Ok
}

fn select_rust(p: &mut Problem) -> Status {
    p.ints[0] = aux::select(p.scalars[0], p.scalars[1]) as i32;
    Status::Ok
}

fn select_fortran(p: &mut Problem) -> Status {
    let [mut a, mut b, _] = p.scalars[..] else { unreachable!() };
    p.ints[0] = (unsafe { ffi::select_(&mut a, &mut b) } != 0) as i32;
    Status::Ok
}
