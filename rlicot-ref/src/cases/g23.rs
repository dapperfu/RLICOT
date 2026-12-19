//! Comparison cases for group g23: tb01id tb01md tb01nd tb01td tb01ty tb01ud tb01vy tb01wd tb01xd tb01yd tb01zd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use crate::keep_band;
use rlicot::t::tb01;

/// O(n^3) reductions with an inner rank loop or QR iteration: keep the benchmark short.
const CUBIC_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "tb01id", sizes: &[8, 64, 256], illegal: &[tb01id_bad_maxred], make: tb01id_make, rust: tb01id_rust, fortran: tb01id_fortran, ..Case::DEFAULT },
    Case { name: "tb01md", sizes: CUBIC_SIZES, illegal: &[tb01mn_bad_u], make: tb01md_make, rust: tb01md_rust, fortran: tb01md_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "tb01nd", sizes: CUBIC_SIZES, illegal: &[tb01mn_bad_u], make: tb01nd_make, rust: tb01nd_rust, fortran: tb01nd_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "tb01yd", illegal: &[tb01yd_bad_b], make: tb01yd_make, rust: tb01yd_rust, fortran: tb01yd_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "tb01xd", illegal: &[tb01xd_bad_kl], make: tb01xd_make, rust: tb01xd_rust, fortran: tb01xd_fortran, clean: tb01xd_clean, bitwise: true, ..Case::DEFAULT },
    Case { name: "tb01ty", make: tb01ty_make, rust: tb01ty_rust, fortran: tb01ty_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "tb01td", sizes: &[8, 64, 256], illegal: &[tb01td_bad_d], make: tb01td_make, rust: tb01td_rust, fortran: tb01td_fortran,
        known_mismatch: Some("Rust dgebal (used by tb01td) is the pre-LAPACK-3.5 algorithm with 1-norm row/column sums; the reference liblapack DGEBAL uses DNRM2 2-norms (confirmed in gdb: dgebal_ calls dnrm2_), so balancing scale factors and A differ"), ..Case::DEFAULT },
    Case { name: "tb01vy", sizes: CUBIC_SIZES, illegal: &[tb01vy_bad_theta], make: tb01vy_make, rust: tb01vy_rust, fortran: tb01vy_fortran, ..Case::DEFAULT },
    Case { name: "tb01wd", sizes: CUBIC_SIZES, illegal: &[tb01wd_bad_u], make: tb01wd_make, rust: tb01wd_rust, fortran: tb01wd_fortran, clean: tb01wd_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "tb01ud", sizes: CUBIC_SIZES, illegal: &[tb01ud_bad_b], make: tb01ud_make, rust: tb01ud_rust, fortran: tb01ud_fortran, clean: controllable_clean, tol_k: 64.0, ..Case::DEFAULT },
    // No illegal input: every Rust shape error is invisible to Fortran (B has no leading dimension; C is checked only by LDC >= P).
    Case { name: "tb01zd", sizes: CUBIC_SIZES, make: tb01zd_make, rust: tb01zd_rust, fortran: tb01zd_fortran, clean: controllable_clean, tol_k: 64.0, ..Case::DEFAULT },
];

/// Random sizes 0..=3 for the input/output counts.
fn small(rng: &mut SmallRng) -> usize {
    rng.random_range(0..4)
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

// ---- TB01XD: pertransposed dual system. mats = [A, B (n x mx), C (mx x n), D (mx x mx)]; ints = [jobd, m, p, kl, ku] ----

const JOBD: [(tb01::JobD, u8); 2] = [(tb01::JobD::WithD, b'D'), (tb01::JobD::ZeroD, b'Z')];

fn tb01xd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (small(rng), small(rng));
    let mx = m.max(p);
    let top = n.saturating_sub(1) as i32;
    let ints = vec![rng.random_range(0..2), m as i32, p as i32, rng.random_range(0..=top), rng.random_range(0..=top)];
    Problem { mats: vec![random_mat(rng, n, n), random_mat(rng, n, mx), random_mat(rng, mx, n), random_mat(rng, mx, mx)], ints, ..Default::default() }
}

fn tb01xd_rust(p: &mut Problem) -> Status {
    let jobd = pick(&JOBD, p.ints[0]).0;
    let [m, pp, kl, ku] = [1, 2, 3, 4].map(|k| p.ints[k] as usize);
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tb01::tb01xd(jobd, m, pp, kl, ku, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()))
}

fn tb01xd_fortran(p: &mut Problem) -> Status {
    let jobd = pick(&JOBD, p.ints[0]).1;
    let [mut m, mut pp, mut kl, mut ku] = [1, 2, 3, 4].map(|k| p.ints[k]);
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut info) = (dim(a.nrows()), 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    unsafe {
        ffi::tb01xd_(&jobd, &mut n, &mut m, &mut pp, &mut kl, &mut ku, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut info, 1);
    }
    Status::from_info(info)
}

/// Outputs: the band of A, P C' (n x p) in B, B' P (m x n) in C, D' (m x p) in D when jobd = 'D'.
fn tb01xd_clean(p: &mut Problem) {
    let [m, pp, kl, ku] = [1, 2, 3, 4].map(|k| p.ints[k] as usize);
    let with_d = p.ints[0] == 0;
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    keep_band(a, kl, ku);
    *b = b.subcols(0, pp).to_owned();
    *c = c.subrows(0, m).to_owned();
    *d = if with_d { d.submatrix(0, 0, m, pp).to_owned() } else { Mat::zeros(0, 0) };
}

/// KL = N: Rust "KL", Fortran INFO = -5.
fn tb01xd_bad_kl() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, 2), ones(2, BAD_N), ones(2, 2)], ints: vec![0, 2, 2, BAD_N as i32, 0], ..Default::default() }
}

// ---- TB01TY: power-of-2 balancing of a block. mats = [X, bvect]; scalars = [size]; ints = [mode, ioff, joff, nrow, ncol] ----

const TY_MODE: [(tb01::BalanceMode, i32); 2] = [(tb01::BalanceMode::Columns, 1), (tb01::BalanceMode::Rows, 0)];

fn tb01ty_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (rows, cols) = (n + 3, n + 2);
    let mut x = Mat::from_fn(rows, cols, |_, _| rng.random_range(-1.0..1.0) * 10f64.powi(rng.random_range(-8..=8)));
    // A zero row and column, so the "negligible" branch (scale 1) is taken.
    let (zr, zc) = (rng.random_range(0..rows), rng.random_range(0..cols));
    x.row_mut(zr).fill(0.0);
    x.col_mut(zc).fill(0.0);
    let (ioff, joff) = (rng.random_range(0..=3), rng.random_range(0..=2));
    let (nrow, ncol) = (rng.random_range(0..=rows - ioff), rng.random_range(0..=cols - joff));
    let ints = vec![rng.random_range(0..2), ioff as i32, joff as i32, nrow as i32, ncol as i32];
    let size = rng.random_range(-3.0..3.0f64) + 3.5;
    Problem { mats: vec![x, Mat::zeros(rows.max(cols), 1)], scalars: vec![size], ints }
}

fn tb01ty_rust(p: &mut Problem) -> Status {
    let mode = TY_MODE[p.ints[0] as usize].0;
    let [ioff, joff, nrow, ncol] = [1, 2, 3, 4].map(|k| p.ints[k] as usize);
    let [x, bv] = &mut p.mats[..] else { unreachable!() };
    tb01::tb01ty(mode, ioff, joff, nrow, ncol, p.scalars[0], x.as_mut(), bv.col_as_slice_mut(0));
    Status::Ok
}

fn tb01ty_fortran(p: &mut Problem) -> Status {
    let mut mode = TY_MODE[p.ints[0] as usize].1;
    let [mut ioff, mut joff, mut nrow, mut ncol] = [1, 2, 3, 4].map(|k| p.ints[k]);
    let mut size = p.scalars[0];
    let [x, bv] = &mut p.mats[..] else { unreachable!() };
    let mut ldx = ld(x);
    unsafe {
        ffi::tb01ty_(&mut mode, &mut ioff, &mut joff, &mut nrow, &mut ncol, &mut size, x.as_ptr_mut(), &mut ldx, bv.as_ptr_mut());
    }
    Status::Ok
}

// ---- TB01TD: permute and balance (A, B, C, D). mats = [A, B, C, D, scstat, scin, scout]; ints = [low, igh] ----

fn tb01td_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (small(rng) + 1, small(rng) + 1);
    let g = grades(rng, n);
    // Sparse half the time, so DGEBAL finds rows/columns to permute out.
    let sparse = rng.random_bool(0.5);
    let a = Mat::from_fn(n, n, |i, j| {
        let v = rng.random_range(-1.0..1.0) * g[j] / g[i];
        if sparse && i > j && rng.random_bool(0.9) { 0.0 } else { v }
    });
    let b = Mat::from_fn(n, m, |i, _| rng.random_range(-1.0..1.0) * 10f64.powi(rng.random_range(-4..=4)) / g[i]);
    let c = Mat::from_fn(p, n, |_, j| rng.random_range(-1.0..1.0) * 10f64.powi(rng.random_range(-4..=4)) * g[j]);
    let d = random_mat(rng, p, m);
    Problem { mats: vec![a, b, c, d, Mat::zeros(n, 1), Mat::zeros(m, 1), Mat::zeros(p, 1)], ints: vec![0, 0], ..Default::default() }
}

fn tb01td_rust(p: &mut Problem) -> Status {
    let [a, b, c, d, st, si, so] = &mut p.mats[..] else { unreachable!() };
    let r = tb01::tb01td(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut());
    if let Ok(o) = &r {
        st.col_as_slice_mut(0).copy_from_slice(&o.scstat);
        si.col_as_slice_mut(0).copy_from_slice(&o.scin);
        so.col_as_slice_mut(0).copy_from_slice(&o.scout);
        p.ints = vec![o.low as i32 + 1, o.igh as i32];
    }
    Status::from_result(&r)
}

fn tb01td_fortran(p: &mut Problem) -> Status {
    let [a, b, c, d, st, si, so] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp, mut info) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()), 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let (mut low, mut igh) = (0, 0);
    let mut dwork = vec![0.0; a.nrows().max(1)];
    unsafe {
        ffi::tb01td_(&mut n, &mut m, &mut pp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, &mut low, &mut igh, st.as_ptr_mut(), si.as_ptr_mut(), so.as_ptr_mut(), dwork.as_mut_ptr(), &mut info);
    }
    p.ints = vec![low, igh];
    Status::from_info(info)
}

/// D must have p = 9 rows but has 8: Rust "D", Fortran LDD < P (INFO = -11).
fn tb01td_bad_d() -> Problem {
    Problem {
        mats: vec![ones(5, 5), ones(5, 2), ones(BAD_N, 5), ones(SHORT, 2), Mat::zeros(5, 1), Mat::zeros(2, 1), Mat::zeros(BAD_N, 1)],
        ints: vec![0, 0],
        ..Default::default()
    }
}

// ---- TB01VY: system from output normal form parameters. mats = [theta, A, B, C, D, x0]; ints = [apply] ----

const APPLY: [(tb01::Apply, u8); 2] = [(tb01::Apply::Bijective, b'A'), (tb01::Apply::None, b'N')];

/// With APPLY = 'N' each l-block of the A/C parameters must have norm < 1, so it is scaled to norm <= 1/2.
fn tb01vy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, l) = (small(rng), small(rng) + usize::from(rng.random_bool(0.9)));
    let apply = rng.random_range(0..2);
    let len = n * (l + m + 1) + l * m;
    let mut theta = random_mat(rng, len, 1);
    if apply == 1 {
        for i in 0..n {
            let blk = (i * l..(i + 1) * l).map(|k| theta[(k, 0)].powi(2)).sum::<f64>().sqrt();
            for k in i * l..(i + 1) * l {
                theta[(k, 0)] *= 0.5 / blk.max(0.5);
            }
        }
    }
    let mats = vec![theta, Mat::zeros(n, n), Mat::zeros(n, m), Mat::zeros(l, n), Mat::zeros(l, m), Mat::zeros(n, 1)];
    Problem { mats, ints: vec![apply], ..Default::default() }
}

fn tb01vy_rust(p: &mut Problem) -> Status {
    let apply = pick(&APPLY, p.ints[0]).0;
    let [th, a, b, c, d, x0] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tb01::tb01vy(apply, th.col_as_slice(0), a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), x0.col_as_slice_mut(0)))
}

fn tb01vy_fortran(p: &mut Problem) -> Status {
    let apply = pick(&APPLY, p.ints[0]).1;
    let [th, a, b, c, d, x0] = &mut p.mats[..] else { unreachable!() };
    let (n, l) = (a.nrows(), c.nrows());
    let (mut nn, mut m, mut ll, mut lt, mut info) = (dim(n), dim(b.ncols()), dim(l), dim(th.nrows()), 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let mut ldwork = dim((n * (n + l + 1)).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tb01vy_(&apply, &mut nn, &mut m, &mut ll, th.as_ptr_mut(), &mut lt, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, x0.as_ptr_mut(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    Status::from_info(info)
}

/// THETA one entry short: Rust "LTHETA", Fortran INFO = -6.
fn tb01vy_bad_theta() -> Problem {
    let (n, m, l) = (3, 2, 2);
    let len = n * (l + m + 1) + l * m - 1;
    Problem {
        mats: vec![Mat::zeros(len, 1), Mat::zeros(n, n), Mat::zeros(n, m), Mat::zeros(l, n), Mat::zeros(l, m), Mat::zeros(n, 1)],
        ints: vec![0],
        ..Default::default()
    }
}

// ---- TB01WD: real Schur form of A applied to (A, B, C). mats = [A, B, C, U, wr, wi] ----

fn tb01wd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (small(rng), small(rng));
    let mats = vec![random_mat(rng, n, n), random_mat(rng, n, m), random_mat(rng, p, n), Mat::zeros(n, n), Mat::zeros(n, 1), Mat::zeros(n, 1)];
    Problem { mats, ..Default::default() }
}

fn tb01wd_rust(p: &mut Problem) -> Status {
    let [a, b, c, u, wr, wi] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tb01::tb01wd(a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), wr.col_as_slice_mut(0), wi.col_as_slice_mut(0)))
}

fn tb01wd_fortran(p: &mut Problem) -> Status {
    let [a, b, c, u, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (mut nn, mut m, mut pp, mut info) = (dim(n), dim(b.ncols()), dim(c.nrows()), 0);
    let (mut lda, mut ldb, mut ldc, mut ldu) = (ld(a), ld(b), ld(c), ld(u));
    let mut ldwork = dim(n * (n + 64).max(3) + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tb01wd_(&mut nn, &mut m, &mut pp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            u.as_ptr_mut(), &mut ldu, wr.as_ptr_mut(), wi.as_ptr_mut(), dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    Status::from_info(info)
}

/// Purpose: Compare TB01WD by quantities that do not depend on which real Schur form was found.
/// Rationale: The Rust DGEES and the reference LAPACK DGEES may choose different shift sequences,
/// so the eigenvalue order on the diagonal of T, and with it T and U, legitimately differ. U T U',
/// U (U'B) and (CU) U' reproduce the input A, B, C; the eigenvalues are compared sorted; the part of T
/// below its subdiagonal must be zero in both.
/// Assumptions: Conjugate pairs share the same real part on each side, so sorting keeps pairs together.
fn tb01wd_clean(p: &mut Problem) {
    let [a, b, c, u, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let mut low = a.clone();
    for j in 0..n {
        for i in 0..(j + 2).min(n) {
            low[(i, j)] = 0.0;
        }
    }
    let mut ev: Vec<(f64, f64)> = (0..n).map(|i| (wr[(i, 0)], wi[(i, 0)])).collect();
    ev.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let evs = Mat::from_fn(n, 2, |i, k| if k == 0 { ev[i].0 } else { ev[i].1 });
    let a0 = &*u * &*a * u.transpose();
    let b0 = &*u * &*b;
    let c0 = &*c * u.transpose();
    p.mats = vec![a0, b0, c0, low, evs];
}

/// U must be 9 x 9 but is 8 x 8: Rust "U", Fortran LDU < N (INFO = -11).
fn tb01wd_bad_u() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, 2), ones(2, BAD_N), ones(SHORT, SHORT), Mat::zeros(BAD_N, 1), Mat::zeros(BAD_N, 1)],
        ..Default::default()
    }
}

// ---- TB01UD / TB01ZD: controllable realization. mats = [A, B, C, Z, tau]; scalars = [tol]; ints = [jobz, ncont, (UD: indcon, nblk...)] ----

const JOBZ: [(tb01::JobZ, u8); 3] = [(tb01::JobZ::None, b'N'), (tb01::JobZ::Factored, b'F'), (tb01::JobZ::Identity, b'I')];

/// A system whose controllable part has order `nc` (random, sometimes n): A = [A11 A12; 0 A22], B = [B1; 0].
/// The structural zeros make the rank decisions exact, so both sides find the same order.
fn uncontrollable(n: usize, m: usize, p: usize, rng: &mut SmallRng) -> [Mat<f64>; 3] {
    let nc = if rng.random_bool(0.5) { n } else { rng.random_range(0..=n) };
    let mut a = random_mat(rng, n, n);
    let mut b = random_mat(rng, n, m);
    for j in 0..nc {
        for i in nc..n {
            a[(i, j)] = 0.0;
        }
    }
    for j in 0..m {
        for i in nc..n {
            b[(i, j)] = 0.0;
        }
    }
    [a, b, random_mat(rng, p, n)]
}

fn controllable_make(n: usize, m: usize, rng: &mut SmallRng) -> Problem {
    let p = small(rng);
    let [a, b, c] = uncontrollable(n, m, p, rng);
    let jobz = rng.random_range(0..3);
    let zd = if jobz == 0 { 0 } else { n };
    let tol = if rng.random_bool(0.5) { 0.0 } else { 1e-10 };
    let mut ints = vec![jobz, 0, 0];
    ints.extend(std::iter::repeat_n(0, n));
    Problem { mats: vec![a, b, c, Mat::zeros(zd, zd), Mat::zeros(n, 1)], scalars: vec![tol], ints }
}

fn tb01ud_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = if rng.random_bool(0.2) { n + 1 } else { rng.random_range(1..=3) };
    controllable_make(n, m, rng)
}

fn tb01ud_rust(p: &mut Problem) -> Status {
    let jobz = pick(&JOBZ, p.ints[0]).0;
    let [a, b, c, z, tau] = &mut p.mats[..] else { unreachable!() };
    let r = tb01::tb01ud(jobz, a.as_mut(), b.as_mut(), c.as_mut(), p.scalars[0]);
    if let Ok(o) = &r {
        *z = o.z.clone();
        tau.col_as_slice_mut(0).copy_from_slice(&o.tau);
        p.ints[1] = o.ncont as i32;
        p.ints[2] = o.indcon as i32;
        for (k, &b) in o.nblk.iter().enumerate() {
            p.ints[3 + k] = b as i32;
        }
    }
    Status::from_result(&r)
}

fn tb01ud_fortran(p: &mut Problem) -> Status {
    let jobz = pick(&JOBZ, p.ints[0]).1;
    let mut tol = p.scalars[0];
    let [a, b, c, z, tau] = &mut p.mats[..] else { unreachable!() };
    let (n, m, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut nn, mut mm, mut ppp, mut info) = (dim(n), dim(m), dim(pp), 0);
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(b), ld(c));
    let mut zdummy = [0.0];
    let (zptr, mut ldz) = if z.nrows() == 0 { (zdummy.as_mut_ptr(), 1) } else { (z.as_ptr_mut(), ld(z)) };
    let (mut ncont, mut indcon) = (0, 0);
    let mut nblk = vec![0i32; n.max(1)];
    let mut iwork = vec![0i32; m.max(1)];
    let mut ldwork = dim((n + m + pp) * 64 + 3 * m + 1);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tb01ud_(&jobz, &mut nn, &mut mm, &mut ppp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            &mut ncont, &mut indcon, nblk.as_mut_ptr(), zptr, &mut ldz, tau.as_ptr_mut(), &mut tol, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    p.ints[1] = ncont;
    p.ints[2] = indcon;
    for k in 0..indcon as usize {
        p.ints[3 + k] = nblk[k];
    }
    Status::from_info(info)
}

/// JOBZ = 'F' defines Z only strictly below the diagonal.
fn controllable_clean(p: &mut Problem) {
    if p.ints[0] == 1 {
        let z = &mut p.mats[3];
        for j in 0..z.ncols() {
            for i in 0..=j.min(z.nrows().saturating_sub(1)) {
                z[(i, j)] = 0.0;
            }
        }
    }
}

/// B must have 9 rows but has 8: Rust "B", Fortran LDB < N (INFO = -8).
fn tb01ud_bad_b() -> Problem {
    let mut ints = vec![0, 0, 0];
    ints.extend([0; BAD_N]);
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 2), ones(2, BAD_N), Mat::zeros(0, 0), Mat::zeros(BAD_N, 1)], scalars: vec![0.0], ints }
}

fn tb01zd_make(n: usize, rng: &mut SmallRng) -> Problem {
    controllable_make(n, 1, rng)
}

fn tb01zd_rust(p: &mut Problem) -> Status {
    let jobz = pick(&JOBZ, p.ints[0]).0;
    let [a, b, c, z, tau] = &mut p.mats[..] else { unreachable!() };
    let r = tb01::tb01zd(jobz, a.as_mut(), b.col_mut(0), c.as_mut(), p.scalars[0]);
    if let Ok(o) = &r {
        *z = o.z.clone();
        tau.col_as_slice_mut(0).copy_from_slice(&o.tau);
        p.ints[1] = o.ncont as i32;
    }
    Status::from_result(&r)
}

fn tb01zd_fortran(p: &mut Problem) -> Status {
    let jobz = pick(&JOBZ, p.ints[0]).1;
    let mut tol = p.scalars[0];
    let [a, b, c, z, tau] = &mut p.mats[..] else { unreachable!() };
    let (n, pp) = (a.nrows(), c.nrows());
    let (mut nn, mut ppp, mut info, mut ncont) = (dim(n), dim(pp), 0, 0);
    let (mut lda, mut ldc) = (ld(a), ld(c));
    let mut zdummy = [0.0];
    let (zptr, mut ldz) = if z.nrows() == 0 { (zdummy.as_mut_ptr(), 1) } else { (z.as_ptr_mut(), ld(z)) };
    let mut ldwork = dim((n + pp) * 64 + 1);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tb01zd_(&jobz, &mut nn, &mut ppp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), c.as_ptr_mut(), &mut ldc, &mut ncont,
            zptr, &mut ldz, tau.as_ptr_mut(), &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    p.ints[1] = ncont;
    Status::from_info(info)
}
