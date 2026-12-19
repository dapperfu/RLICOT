//! Comparison cases for group g23: tb01id tb01md tb01nd tb01td tb01ty tb01ud tb01vy tb01wd tb01xd tb01yd tb01zd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::t::tb01;

/// O(n^3) reductions with an inner rank loop or QR iteration: keep the benchmark short.
const CUBIC_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "tb01id", sizes: &[8, 64, 256], illegal: &[tb01id_bad_maxred], make: tb01id_make, rust: tb01id_rust, fortran: tb01id_fortran, ..Case::DEFAULT },
    Case { name: "tb01md", sizes: CUBIC_SIZES, illegal: &[tb01mn_bad_u], make: tb01md_make, rust: tb01md_rust, fortran: tb01md_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "tb01nd", sizes: CUBIC_SIZES, illegal: &[tb01mn_bad_u], make: tb01nd_make, rust: tb01nd_rust, fortran: tb01nd_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "tb01yd", illegal: &[tb01yd_bad_b], make: tb01yd_make, rust: tb01yd_rust, fortran: tb01yd_fortran, bitwise: true, ..Case::DEFAULT },
];

/// Random sizes 0..=3 for the input/output counts.
fn small(rng: &mut SmallRng) -> usize {
    rng.random_range(0..4)
}

/// Column vector as a Problem matrix.
fn col(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

/// `D^-1 X D`-style grading: row/column factors 10^k, k in -3..=3, so balancing has work to do.
fn grades(rng: &mut SmallRng, n: usize) -> Vec<f64> {
    (0..n).map(|_| 10f64.powi(rng.random_range(-3..=3))).collect()
}

// ---- TB01ID: balance [A B; C 0]. mats = [A, B, C, scale]; scalars = [maxred in, maxred out]; ints = [job] ----

const BAL_JOB: [(tb01::BalanceJob, u8); 4] =
    [(tb01::BalanceJob::All, b'A'), (tb01::BalanceJob::B, b'B'), (tb01::BalanceJob::C, b'C'), (tb01::BalanceJob::None, b'N')];

fn tb01id_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (small(rng), small(rng));
    let g = grades(rng, n);
    let a = Mat::from_fn(n, n, |i, j| rng.random_range(-1.0..1.0) * g[j] / g[i]);
    let b = Mat::from_fn(n, m, |i, _| rng.random_range(-1.0..1.0) / g[i]);
    let c = Mat::from_fn(p, n, |_, j| rng.random_range(-1.0..1.0) * g[j]);
    let maxred = if rng.random_bool(0.5) { 0.0 } else { rng.random_range(1.0..100.0) };
    Problem { mats: vec![a, b, c, Mat::zeros(n, 1)], scalars: vec![maxred, 0.0], ints: vec![rng.random_range(0..4)] }
}

fn tb01id_rust(p: &mut Problem) -> Status {
    let job = pick(&BAL_JOB, p.ints[0]).0;
    let [a, b, c, s] = &mut p.mats[..] else { unreachable!() };
    let r = tb01::tb01id(job, p.scalars[0], a.as_mut(), b.as_mut(), c.as_mut());
    if let Ok((scale, red)) = &r {
        s.col_as_slice_mut(0).copy_from_slice(scale);
        p.scalars[1] = *red;
    }
    Status::from_result(&r)
}

fn tb01id_fortran(p: &mut Problem) -> Status {
    let job = pick(&BAL_JOB, p.ints[0]).1;
    let mut maxred = p.scalars[0];
    let [a, b, c, s] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp, mut info) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()), 0);
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(b), ld(c));
    unsafe {
        ffi::tb01id_(&job, &mut n, &mut m, &mut pp, &mut maxred, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, s.as_ptr_mut(), &mut info, 1);
    }
    if info == 0 {
        p.scalars[1] = maxred;
    }
    Status::from_info(info)
}

/// 0 < MAXRED < 1: Rust "MAXRED", Fortran INFO = -5.
fn tb01id_bad_maxred() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, 2), ones(2, BAD_N), Mat::zeros(BAD_N, 1)], scalars: vec![0.5, 0.0], ints: vec![0] }
}

// ---- TB01MD / TB01ND: controller / observer Hessenberg form. mats = [A, B or C, U]; ints = [jobu, uplo] ----

const JOBU: [(tb01::JobU, u8); 3] = [(tb01::JobU::None, b'N'), (tb01::JobU::Identity, b'I'), (tb01::JobU::Update, b'U')];

/// `second` is B (n x m) for TB01MD, C (p x n) for TB01ND; m or p ranges over 0..=n+2 so both loops run.
fn tb01mn_make(n: usize, rng: &mut SmallRng, observer: bool) -> Problem {
    let k = rng.random_range(0..=(n + 2).min(12));
    let second = if observer { random_mat(rng, k, n) } else { random_mat(rng, n, k) };
    Problem { mats: vec![random_mat(rng, n, n), second, random_mat(rng, n, n)], ints: modes(rng, &[3, 2]), ..Default::default() }
}

fn tb01md_make(n: usize, rng: &mut SmallRng) -> Problem {
    tb01mn_make(n, rng, false)
}

fn tb01md_rust(p: &mut Problem) -> Status {
    let (jobu, uplo) = (pick(&JOBU, p.ints[0]).0, pick(&UPLO, p.ints[1]).0);
    let [a, b, u] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tb01::tb01md(jobu, uplo, a.as_mut(), b.as_mut(), u.as_mut()))
}

fn tb01md_fortran(p: &mut Problem) -> Status {
    let (jobu, uplo) = (pick(&JOBU, p.ints[0]).1, pick(&UPLO, p.ints[1]).1);
    let [a, b, u] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut info) = (dim(a.nrows()), dim(b.ncols()), 0);
    let (mut lda, mut ldb, mut ldu) = (ld(a), ld(b), ld(u));
    let mut dwork = vec![0.0; a.nrows() + b.ncols() + 1];
    unsafe {
        ffi::tb01md_(&jobu, &uplo, &mut n, &mut m, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, u.as_ptr_mut(), &mut ldu,
            dwork.as_mut_ptr(), &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// JOBU = 'I' with U 8 x 8 for n = 9: Rust "U", Fortran LDU < N (INFO = -10 for MD and ND).
fn tb01mn_bad_u() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, BAD_N), ones(SHORT, SHORT)], ints: vec![1, 0], ..Default::default() }
}

fn tb01nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    tb01mn_make(n, rng, true)
}

fn tb01nd_rust(p: &mut Problem) -> Status {
    let (jobu, uplo) = (pick(&JOBU, p.ints[0]).0, pick(&UPLO, p.ints[1]).0);
    let [a, c, u] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tb01::tb01nd(jobu, uplo, a.as_mut(), c.as_mut(), u.as_mut()))
}

fn tb01nd_fortran(p: &mut Problem) -> Status {
    let (jobu, uplo) = (pick(&JOBU, p.ints[0]).1, pick(&UPLO, p.ints[1]).1);
    let [a, c, u] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut pp, mut info) = (dim(a.nrows()), dim(c.nrows()), 0);
    let (mut lda, mut ldc, mut ldu) = (ld(a), ld(c), ld(u));
    let mut dwork = vec![0.0; a.nrows() + c.nrows() + 1];
    unsafe {
        ffi::tb01nd_(&jobu, &uplo, &mut n, &mut pp, a.as_ptr_mut(), &mut lda, c.as_ptr_mut(), &mut ldc, u.as_ptr_mut(), &mut ldu,
            dwork.as_mut_ptr(), &mut info, 1, 1);
    }
    Status::from_info(info)
}

// ---- TB01YD: reverse the state order. mats = [A, B, C] ----

fn tb01yd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (small(rng), small(rng));
    Problem { mats: vec![random_mat(rng, n, n), random_mat(rng, n, m), random_mat(rng, p, n)], ..Default::default() }
}

fn tb01yd_rust(p: &mut Problem) -> Status {
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tb01::tb01yd(a.as_mut(), b.as_mut(), c.as_mut()))
}

fn tb01yd_fortran(p: &mut Problem) -> Status {
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp, mut info) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()), 0);
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(b), ld(c));
    unsafe {
        ffi::tb01yd_(&mut n, &mut m, &mut pp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, &mut info);
    }
    Status::from_info(info)
}

/// B must have 9 rows but has 8: Rust "B", Fortran LDB < N (INFO = -6).
fn tb01yd_bad_b() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 2), ones(2, BAD_N)], ..Default::default() }
}
