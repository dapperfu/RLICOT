//! Comparison cases for group g23: tb01id tb01md tb01nd tb01td tb01ty tb01ud tb01vy tb01wd tb01xd tb01yd tb01zd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::t::tb01;

/// O(n^3) reductions with an inner rank loop or QR iteration: keep the benchmark short.
const CUBIC_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "tb01id", sizes: &[8, 64, 256], illegal: &[tb01id_bad_maxred], make: tb01id_make, rust: tb01id_rust, fortran: tb01id_fortran, ..Case::DEFAULT },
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
