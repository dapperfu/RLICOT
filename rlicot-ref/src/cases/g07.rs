//! Comparison cases for group g07: mb02cd mb02cu mb02cv mb02cx mb02cy mb02dd mb02ed mb02fd mb02gd mb02hd mb02id mb02jd mb02kd mb02md mb02ny mb02od.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::la::dlange::Norm;
use rlicot::m::mb02;

pub const CASES: &[Case] = &[
    Case { name: "mb02od", illegal: &[mb02od_bad_a as fn() -> Problem], make: mb02od_make, rust: mb02od_rust, fortran: mb02od_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02ny", make: mb02ny_make, rust: mb02ny_rust, fortran: mb02ny_fortran, ..Case::DEFAULT },
    Case { name: "mb02md", sizes: &[8, 64, 256], make: mb02md_make, rust: mb02md_rust, fortran: mb02md_fortran, clean: mb02md_clean, tol_k: 1e4, ..Case::DEFAULT },
    // Fortran may use a fast Hartley transform instead of block products: agreement only to rounding of the transform.
    Case { name: "mb02kd", sizes: &[8, 64, 256], make: mb02kd_make, rust: mb02kd_rust, fortran: mb02kd_fortran, clean: mb02kd_clean, tol_k: 256.0, ..Case::DEFAULT },
    // The Fortran uses the generalized Schur algorithm, the port a Householder QR of the explicit T: agreement to conditioning.
    Case { name: "mb02id", sizes: TOEP_SIZES, illegal: &[mb02id_bad_n as fn() -> Problem], make: mb02id_make, rust: mb02id_rust, fortran: mb02id_fortran, clean: mb02id_clean, tol_k: 1e4, ..Case::DEFAULT },
    Case { name: "mb02jd", sizes: TOEP_SIZES, make: mb02jd_make, rust: mb02jd_rust, fortran: mb02jd_fortran, clean: mb02jd_clean, tol_k: 1e4, ..Case::DEFAULT },
    Case { name: "mb02ed", sizes: TOEP_SIZES, illegal: &[mb02ed_bad_t as fn() -> Problem], make: mb02ed_make, rust: mb02ed_rust, fortran: mb02ed_fortran, clean: mb02ed_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02cd", sizes: TOEP_SIZES, make: mb02cd_make, rust: mb02cd_rust, fortran: mb02cd_fortran, clean: mb02cd_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02cx", sizes: TOEP_SIZES, illegal: &[mb02cx_bad_k as fn() -> Problem], make: mb02cx_make, rust: mb02cx_rust, fortran: mb02cx_fortran, clean: mb02cx_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02cy", sizes: TOEP_SIZES, make: mb02cy_make, rust: mb02cy_rust, fortran: mb02cy_fortran, clean: mb02cy_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02cu", sizes: TOEP_SIZES, illegal: &[mb02cu_bad_q as fn() -> Problem], make: mb02cu_make, rust: mb02cu_rust, fortran: mb02cu_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02cv", sizes: TOEP_SIZES, make: mb02cv_make, rust: mb02cv_rust, fortran: mb02cv_fortran, clean: mb02cv_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02dd", sizes: TOEP_SIZES, make: mb02dd_make, rust: mb02dd_rust, fortran: mb02dd_fortran, clean: mb02dd_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02fd", sizes: TOEP_SIZES, illegal: &[mb02fd_bad_s as fn() -> Problem], make: mb02fd_make, rust: mb02fd_rust, fortran: mb02fd_fortran, clean: mb02fd_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02gd", sizes: TOEP_SIZES, illegal: &[mb02gd_bad_nl as fn() -> Problem], make: mb02gd_make, rust: mb02gd_rust, fortran: mb02gd_fortran, clean: mb02gd_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02hd", sizes: TOEP_SIZES, illegal: &[mb02hd_bad_ml as fn() -> Problem], make: mb02hd_make, rust: mb02hd_rust, fortran: mb02hd_fortran, clean: mb02hd_clean, tol_k: 64.0, known_mismatch: Some("TRIU=T, K=L=2, M=3, ML=2, N=2, NU=0, S=2 (n=5 seed=8): Rust MB02CU step returns INFO=1 (rank deficient) where Fortran factors the full-rank 6x4 T; port bug in the triangular-structure path"), ..Case::DEFAULT },
];

/// Block Toeplitz routines form or factor a dense T in the port: O(n^3).
const TOEP_SIZES: &[usize] = &[4, 16, 64, 128];

// ---- MB02OD: conditioned triangular solve. mats = [A (k x k), B (m x n)];
// scalars = [alpha, tol, rcond]; ints = [side, uplo, trans, diag, norm] ----

const NORM1I: [(Norm, u8); 2] = [(Norm::One, b'1'), (Norm::Inf, b'I')];

fn mb02od_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2, 2, 2, 2]);
    let (m, cols) = (n, n / 2 + 1);
    let k = if ints[0] == 0 { m } else { cols };
    let mut a = random_mat(rng, k, k);
    keep_triangle(&mut a, ints[1] == 0);
    // Dominant diagonal keeps the solve accurate; sometimes one tiny pivot makes A singular (INFO = 1).
    for i in 0..k {
        a[(i, i)] = rng.random_range(1.0..2.0) * k.max(1) as f64;
    }
    if k > 0 && ints[3] == 0 && rng.random_bool(0.2) {
        let i = rng.random_range(0..k);
        a[(i, i)] = 1e-30;
    }
    let tol = if rng.random_bool(0.5) { 0.0 } else { 1e-6 };
    Problem { mats: vec![a, random_mat(rng, m, cols)], scalars: vec![coef(rng), tol, 0.0], ints }
}

fn mb02od_rust(p: &mut Problem) -> Status {
    let (side, uplo) = (pick(&SIDE2, p.ints[0]).0, pick(&UPLO, p.ints[1]).0);
    let (trans, diag, norm) = (pick(&TRANS, p.ints[2]).0, pick(&DIAG, p.ints[3]).0, pick(&NORM1I, p.ints[4]).0);
    let (alpha, tol) = (p.scalars[0], p.scalars[1]);
    let [a, b] = mats_of(p) else { unreachable!() };
    let r = mb02::mb02od(side, uplo, trans, diag, norm, alpha, a.as_ref(), b.as_mut(), tol);
    if let Ok(rc) = r {
        p.scalars[2] = rc;
    }
    Status::from_result(&r)
}

fn mb02od_fortran(p: &mut Problem) -> Status {
    let (side, uplo) = (pick(&SIDE2, p.ints[0]).1, pick(&UPLO, p.ints[1]).1);
    let (trans, diag, norm) = (pick(&TRANS, p.ints[2]).1, pick(&DIAG, p.ints[3]).1, pick(&NORM1I, p.ints[4]).1);
    let (mut alpha, mut tol, mut rcond) = (p.scalars[0], p.scalars[1], 0.0);
    let [a, b] = mats_of(p) else { unreachable!() };
    let (mut m, mut n, mut lda, mut ldb, mut info) = (dim(b.nrows()), dim(b.ncols()), ld(a), ld(b), 0);
    let k = a.nrows().max(1);
    let mut iwork = vec![0i32; k];
    let mut dwork = vec![0.0; 3 * k];
    unsafe {
        ffi::mb02od_(&side, &uplo, &trans, &diag, &norm, &mut m, &mut n, &mut alpha, a.as_ptr_mut(), &mut lda,
            b.as_ptr_mut(), &mut ldb, &mut rcond, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut info,
            1, 1, 1, 1, 1);
    }
    if info == 0 {
        p.scalars[2] = rcond;
    }
    Status::from_info(info)
}

/// Left side: A must be 9 x 9 but is 8 x 8: Rust "A", Fortran LDA < K (INFO = -10).
fn mb02od_bad_a() -> Problem {
    let mut a = ones(SHORT, SHORT);
    keep_triangle(&mut a, true);
    Problem { mats: vec![a, ones(BAD_N, 3)], scalars: vec![1.0, 0.0, 0.0], ints: vec![0, 0, 0, 0, 0] }
}

// ---- MB02NY: zero a bidiagonal singular value. mats = [Q (p x 1), E (p-1 x 1), U (p+1 x p), V (p x p)];
// ints = [i, k (0-based), updatu, updatv] ----

fn mb02ny_make(n: usize, rng: &mut SmallRng) -> Problem {
    let p = n.max(1);
    let k = rng.random_range(0..p);
    let i = rng.random_range(0..=k);
    let ints = vec![i as i32, k as i32, rng.random_range(0..2), rng.random_range(0..2)];
    let mats = vec![random_mat(rng, p, 1), random_mat(rng, p - 1, 1), random_mat(rng, p + 1, p), random_mat(rng, p, p)];
    Problem { mats, ints, ..Default::default() }
}

fn mb02ny_rust(p: &mut Problem) -> Status {
    let (i, k, uu, uv) = (p.ints[0] as usize, p.ints[1] as usize, p.ints[2] == 1, p.ints[3] == 1);
    let [q, e, u, v] = mats_of(p) else { unreachable!() };
    let u = if uu { Some(u.as_mut()) } else { None };
    let v = if uv { Some(v.as_mut()) } else { None };
    Status::from_result(&mb02::mb02ny(i, k, q.col_as_slice_mut(0), e.col_as_slice_mut(0), u, v))
}

fn mb02ny_fortran(p: &mut Problem) -> Status {
    let (mut i, mut k, mut uu, mut uv) = (p.ints[0] + 1, p.ints[1] + 1, p.ints[2], p.ints[3]);
    let [q, e, u, v] = mats_of(p) else { unreachable!() };
    let (mut m, mut n, mut ldu, mut ldv) = (dim(u.nrows()), dim(v.nrows()), ld(u), ld(v));
    let mut dwork = vec![0.0; 4 * q.nrows() + 4];
    let mut e1 = [0.0];
    let ep = if e.nrows() == 0 { e1.as_mut_ptr() } else { e.as_ptr_mut() };
    unsafe {
        ffi::mb02ny_(&mut uu, &mut uv, &mut m, &mut n, &mut i, &mut k, q.as_ptr_mut(), ep, u.as_ptr_mut(), &mut ldu,
            v.as_ptr_mut(), &mut ldv, dwork.as_mut_ptr());
    }
    Status::Ok
}

// ---- MB02MD: total least squares. mats = [C (max(m,n+l) x (n+l)), X (n x l), S (min(m,n+l) x 1)];
// scalars = [tol, rcond]; ints = [job, m, n, rank, iwarn] ----

const TLS_JOB: [(mb02::TlsJob, u8); 4] =
    [(mb02::TlsJob::Rank, b'R'), (mb02::TlsJob::Tol, b'T'), (mb02::TlsJob::Both, b'B'), (mb02::TlsJob::Neither, b'N')];

fn mb02md_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let job = rng.random_range(0..4);
    let (n, l) = (sz / 2 + 1, rng.random_range(1..3));
    let m = if rng.random_bool(0.7) { sz + 3 } else { sz / 3 };
    let nl = n + l;
    let mut c = Mat::zeros(m.max(nl), nl);
    // Nearly consistent [A | A X0 + noise] gives a well separated TLS problem.
    let a = random_mat(rng, m, n);
    let x0 = random_mat(rng, n, l);
    let b = &a * &x0 + random_mat(rng, m, l) * 1e-3;
    for i in 0..m {
        for j in 0..n {
            c[(i, j)] = a[(i, j)];
        }
        for j in 0..l {
            c[(i, n + j)] = b[(i, j)];
        }
    }
    let rank = rng.random_range(0..=m.min(n)) as i32;
    // JOB = T or B: tol is the noise standard deviation; else a relative tolerance or default.
    let tol = if job == 1 || job == 2 { 1e-3 } else if rng.random_bool(0.5) { 0.0 } else { 1e-8 };
    let s = Mat::zeros(m.min(nl), 1);
    Problem { mats: vec![c, Mat::zeros(n, l), s], scalars: vec![tol, 0.0], ints: vec![job, m as i32, n as i32, rank, 0] }
}

fn mb02md_rust(p: &mut Problem) -> Status {
    let job = pick(&TLS_JOB, p.ints[0]).0;
    let (m, n, rank, tol) = (p.ints[1] as usize, p.ints[2] as usize, p.ints[3] as usize, p.scalars[0]);
    let r = mb02::mb02md(job, m, n, rank, p.mats[0].as_mut(), tol);
    if let Ok(o) = &r {
        p.mats[1] = o.x.clone();
        for (i, s) in o.s.iter().enumerate() {
            p.mats[2][(i, 0)] = *s;
        }
        p.scalars[1] = o.rcond;
        p.ints[3] = o.rank as i32;
        p.ints[4] = o.iwarn;
    }
    Status::from_result(&r)
}

fn mb02md_fortran(p: &mut Problem) -> Status {
    let job = pick(&TLS_JOB, p.ints[0]).1;
    let (mut m, mut n, mut rank, mut tol) = (p.ints[1], p.ints[2], p.ints[3], p.scalars[0]);
    let [c, x, s] = mats_of(p) else { unreachable!() };
    let mut l = dim(c.ncols()) - n;
    let (mut ldc, mut ldx, mut iwarn, mut info) = (ld(c), ld(x), 0, 0);
    let big = c.nrows() + c.ncols();
    let mut ldwork = dim(big * big + 10 * big + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; c.ncols() + 1];
    let mut s1 = [0.0];
    let sp = if s.nrows() == 0 { s1.as_mut_ptr() } else { s.as_ptr_mut() };
    unsafe {
        ffi::mb02md_(&job, &mut m, &mut n, &mut l, &mut rank, c.as_ptr_mut(), &mut ldc, sp, x.as_ptr_mut(), &mut ldx,
            &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1);
    }
    if info == 0 {
        p.scalars[1] = dwork[1];
        p.ints[3] = rank;
        p.ints[4] = iwarn;
    }
    Status::from_info(info)
}

/// C holds right singular vectors, determined only up to sign: compare X, S, RANK, IWARN instead.
/// RCOND is a DLACN2 estimate whose value depends on those signs (seen to differ by ~10%), so it is dropped.
fn mb02md_clean(p: &mut Problem) {
    p.mats[0] = Mat::zeros(0, 0);
    p.scalars[1] = 0.0;
}

// ---- MB02KD: block Toeplitz times matrix. mats = [C, TC, TR, B];
// scalars = [alpha, beta]; ints = [ldblk, trans, k, l, m, n] ----

const LDBLK: [(mb02::Ldblk, u8); 2] = [(mb02::Ldblk::Column, b'C'), (mb02::Ldblk::Row, b'R')];

fn mb02kd_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let md = modes(rng, &[2, 2]);
    let (k, l) = (rng.random_range(1..4), rng.random_range(1..4));
    let (m, n) = (sz / k, sz / l + rng.random_range(0..2));
    let r = rng.random_range(1..4);
    let (mk, nl) = (m * k, n * l);
    let (tc, tr) = if md[0] == 0 {
        (random_mat(rng, mk, l), random_mat(rng, k, n.saturating_sub(1) * l))
    } else {
        (random_mat(rng, m.saturating_sub(1) * k, l), random_mat(rng, k, nl))
    };
    let (br, cr) = if md[1] == 0 { (nl, mk) } else { (mk, nl) };
    let mats = vec![random_mat(rng, cr, r), tc, tr, random_mat(rng, br, r)];
    let ints = vec![md[0], md[1], k as i32, l as i32, m as i32, n as i32];
    Problem { mats, scalars: vec![coef(rng), coef(rng)], ints }
}

fn mb02kd_rust(p: &mut Problem) -> Status {
    let (ldblk, trans) = (pick(&LDBLK, p.ints[0]).0, pick(&TRANS, p.ints[1]).0);
    let [k, l, m, n] = [2, 3, 4, 5].map(|i| p.ints[i] as usize);
    let (alpha, beta) = (p.scalars[0], p.scalars[1]);
    let [c, tc, tr, b] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb02::mb02kd(ldblk, trans, k, l, m, n, alpha, beta, tc.as_ref(), tr.as_ref(), b.as_ref(), c.as_mut()))
}

fn mb02kd_fortran(p: &mut Problem) -> Status {
    let (ldblk, trans) = (pick(&LDBLK, p.ints[0]).1, pick(&TRANS, p.ints[1]).1);
    let [mut k, mut l, mut m, mut n] = [2, 3, 4, 5].map(|i| p.ints[i]);
    let (mut alpha, mut beta) = (p.scalars[0], p.scalars[1]);
    let [c, tc, tr, b] = mats_of(p) else { unreachable!() };
    let mut r = dim(c.ncols());
    let (mut ldtc, mut ldtr, mut ldb, mut ldc, mut info) = (ld(tc), ld(tr), ld(b), ld(c), 0);
    let len = 2 * ((m + n) as usize).next_power_of_two();
    let (ku, lu, ru) = (k as usize, l as usize, r as usize);
    let mut ldwork = dim(len * (ku * lu + ku * ru + lu * ru + 2) + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02kd_(&ldblk, &trans, &mut k, &mut l, &mut m, &mut n, &mut r, &mut alpha, &mut beta, tc.as_ptr_mut(),
            &mut ldtc, tr.as_ptr_mut(), &mut ldtr, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// The output is C only.
fn mb02kd_clean(p: &mut Problem) {
    p.mats.truncate(1);
}

// ---- MB02ID / MB02JD shared: block Toeplitz T (m*k x n*l) from TC (m*k x l) and TR (k x (n-1)*l) ----

/// Random block Toeplitz data with m*k >= n*l (tall), which is full rank almost surely.
fn toeplitz_data(sz: usize, rng: &mut SmallRng) -> (usize, usize, usize, usize, Mat<f64>, Mat<f64>) {
    let (k, l) = (rng.random_range(1..4), rng.random_range(1..4));
    let n = (sz / l).max(1);
    let m = (n * l).div_ceil(k) + rng.random_range(0..3);
    let mut tc = random_mat(rng, m * k, l);
    let tr = random_mat(rng, k, (n - 1) * l);
    // A dominant leading block keeps T well conditioned, so the Schur and QR solutions agree closely.
    for i in 0..k.min(l) {
        tc[(i, i)] += 4.0;
    }
    (k, l, m, n, tc, tr)
}

/// Generous DWORK for the Schur-algorithm routines (MB02ID/JD and relatives).
fn toeplitz_ldwork(k: usize, l: usize, m: usize, n: usize, r: usize) -> usize {
    let (mk, nl) = (m * k, n * l);
    let x = (2 * nl * (l + k) + (6 + n) * l).max((nl + mk + 1) * l + mk);
    2 * (x + n * mk * l + nl + (mk + nl) * (l + 2 * k) + mk * (l + 1) + (nl + mk) * (r + 1) + 6 * l) + 64
}

// ---- MB02ID: block Toeplitz least squares / minimum norm. mats = [B (m*k x rb), C (m*k x rc), TC, TR];
// ints = [job, k, l, m, n] ----

const ID_JOB: [(mb02::IdJob, u8); 3] = [(mb02::IdJob::O, b'O'), (mb02::IdJob::U, b'U'), (mb02::IdJob::A, b'A')];

fn mb02id_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let job = rng.random_range(0..3);
    let (k, l, m, n, tc, tr) = toeplitz_data(sz, rng);
    let (rb, rc) = (rng.random_range(1..4), rng.random_range(1..4));
    let mats = vec![random_mat(rng, m * k, rb), random_mat(rng, m * k, rc), tc, tr];
    Problem { mats, ints: vec![job, k as i32, l as i32, m as i32, n as i32], ..Default::default() }
}

fn mb02id_rust(p: &mut Problem) -> Status {
    let job = pick(&ID_JOB, p.ints[0]).0;
    let [k, l, m, n] = [1, 2, 3, 4].map(|i| p.ints[i] as usize);
    let [b, c, tc, tr] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb02::mb02id(job, k, l, m, n, tc.as_ref(), tr.as_ref(), b.as_mut(), c.as_mut()))
}

fn mb02id_fortran(p: &mut Problem) -> Status {
    let job = pick(&ID_JOB, p.ints[0]).1;
    let [mut k, mut l, mut m, mut n] = [1, 2, 3, 4].map(|i| p.ints[i]);
    let [b, c, tc, tr] = mats_of(p) else { unreachable!() };
    let (mut rb, mut rc) = (dim(b.ncols()), dim(c.ncols()));
    let (mut ldtc, mut ldtr, mut ldb, mut ldc, mut info) = (ld(tc), ld(tr), ld(b), ld(c), 0);
    let mut ldwork = dim(toeplitz_ldwork(k as usize, l as usize, m as usize, n as usize, (rb + rc) as usize));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02id_(&job, &mut k, &mut l, &mut m, &mut n, &mut rb, &mut rc, tc.as_ptr_mut(), &mut ldtc,
            tr.as_ptr_mut(), &mut ldtr, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, dwork.as_mut_ptr(),
            &mut ldwork, &mut info, 1);
    }
    Status::from_info(info)
}

/// The least squares solution is the leading n*l rows of B; the rows below are workspace in the Fortran.
fn mb02id_clean(p: &mut Problem) {
    let nl = (p.ints[2] * p.ints[4]) as usize;
    let b = &mut p.mats[0];
    for j in 0..b.ncols() {
        for i in nl..b.nrows() {
            b[(i, j)] = 0.0;
        }
    }
    p.mats.truncate(2);
}

/// n*l = 9 > m*k = 8: Rust "N", Fortran INFO = -5.
fn mb02id_bad_n() -> Problem {
    Problem { mats: vec![ones(8, 1), ones(8, 1), ones(8, 1), ones(1, 8)], ints: vec![2, 1, 1, 8, 9], ..Default::default() }
}

// ---- MB02JD: block Toeplitz QR. mats = [Q (m*k x p), R (n*l x p), TC, TR]; ints = [job, k, l, m, n] ----

const JD_JOB: [(mb02::JdJob, u8); 2] = [(mb02::JdJob::Q, b'Q'), (mb02::JdJob::R, b'R')];

fn mb02jd_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let job = rng.random_range(0..2);
    let (k, l, m, n, tc, tr) = toeplitz_data(sz, rng);
    let p = (m * k).min(n * l);
    let mats = vec![Mat::zeros(m * k, p), Mat::zeros(n * l, p), tc, tr];
    Problem { mats, ints: vec![job, k as i32, l as i32, m as i32, n as i32], ..Default::default() }
}

fn mb02jd_rust(p: &mut Problem) -> Status {
    let job = pick(&JD_JOB, p.ints[0]).0;
    let [k, l, m, n] = [1, 2, 3, 4].map(|i| p.ints[i] as usize);
    let r = mb02::mb02jd(job, k, l, m, n, p.mats[2].as_ref(), p.mats[3].as_ref());
    if let Ok((q, r)) = &r {
        if let Some(q) = q {
            p.mats[0] = q.clone();
        }
        p.mats[1] = r.clone();
    }
    Status::from_result(&r)
}

fn mb02jd_fortran(p: &mut Problem) -> Status {
    let job = pick(&JD_JOB, p.ints[0]).1;
    let [mut k, mut l, mut m, mut n] = [1, 2, 3, 4].map(|i| p.ints[i]);
    let [q, r, tc, tr] = mats_of(p) else { unreachable!() };
    let pp = dim(q.ncols());
    let (mut p0, mut s) = (0, (pp + l - 1) / l);
    let (mut ldtc, mut ldtr, mut ldq, mut ldr, mut info) = (ld(tc), ld(tr), ld(q), ld(r), 0);
    let mut ldwork = dim(toeplitz_ldwork(k as usize, l as usize, m as usize, n as usize, 1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02jd_(&job, &mut k, &mut l, &mut m, &mut n, &mut p0, &mut s, tc.as_ptr_mut(), &mut ldtc,
            tr.as_ptr_mut(), &mut ldtr, q.as_ptr_mut(), &mut ldq, r.as_ptr_mut(), &mut ldr, dwork.as_mut_ptr(),
            &mut ldwork, &mut info, 1);
    }
    Status::from_info(info)
}

/// Q and R are unique up to one sign per column pair: make R's diagonal nonnegative.
/// R is lower trapezoidal; Q is defined only for JOB = 'Q'.
fn mb02jd_clean(p: &mut Problem) {
    let pp = p.mats[0].ncols();
    keep_triangle(&mut p.mats[1], false);
    for j in 0..pp {
        if p.mats[1][(j, j)] < 0.0 {
            for i in 0..p.mats[1].nrows() {
                p.mats[1][(i, j)] = -p.mats[1][(i, j)];
            }
            for i in 0..p.mats[0].nrows() {
                p.mats[0][(i, j)] = -p.mats[0][(i, j)];
            }
        }
    }
    if p.ints[0] == 1 {
        p.mats[0] = Mat::zeros(0, 0);
    }
    p.mats.truncate(2);
}

// ---- S.p.d. block Toeplitz shared helpers (MB02CD/DD/ED/FD/GD) ----

const TYPET: [(mb02::TypeT, u8); 2] = [(mb02::TypeT::Row, b'R'), (mb02::TypeT::Col, b'C')];

/// Purpose: First block row [T0 T1 ... T(n-1)] (k x n*k) of a symmetric positive definite block Toeplitz matrix.
/// Rationale: Decaying off-diagonal blocks and a dominant symmetric T0 make T block diagonally dominant,
/// hence s.p.d. with moderate condition number, so the Schur algorithm runs to completion on both sides.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
fn spd_toeplitz_row(k: usize, n: usize, rng: &mut SmallRng) -> Mat<f64> {
    let mut t = Mat::zeros(k, n * k);
    let mut off = 0.0;
    for b in 1..n {
        let w = 1.0 / (b * b) as f64;
        for j in 0..k {
            for i in 0..k {
                t[(i, b * k + j)] = w * rng.random_range(-1.0..1.0);
            }
        }
        off += w * k as f64;
    }
    let s = random_mat(rng, k, k);
    for j in 0..k {
        for i in 0..k {
            t[(i, j)] = 0.1 * (s[(i, j)] + s[(j, i)]);
        }
        t[(j, j)] += 2.0 * off + 1.0 + 0.2 * k as f64;
    }
    t
}

/// The row form, or its transpose for TYPET = 'C'.
fn spd_toeplitz(k: usize, n: usize, col: bool, rng: &mut SmallRng) -> Mat<f64> {
    let t = spd_toeplitz_row(k, n, rng);
    if col { t.transpose().to_owned() } else { t }
}

/// Copy `v` into the leading entries of the column matrix `dst`.
fn put_col(dst: &mut Mat<f64>, v: &[f64]) {
    for (i, x) in v.iter().enumerate() {
        dst[(i, 0)] = *x;
    }
}

// ---- MB02ED: solve with s.p.d. block Toeplitz T. mats = [T, B]; ints = [typet, k, n] ----

fn mb02ed_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let col = rng.random_bool(0.5);
    let k = rng.random_range(1..4);
    let n = (sz / k).max(1) + rng.random_range(0..2);
    let nrhs = rng.random_range(0..4);
    let t = spd_toeplitz(k, n, col, rng);
    let b = if col { random_mat(rng, n * k, nrhs) } else { random_mat(rng, nrhs, n * k) };
    Problem { mats: vec![t, b], ints: vec![col as i32, k as i32, n as i32], ..Default::default() }
}

fn mb02ed_rust(p: &mut Problem) -> Status {
    let typet = pick(&TYPET, p.ints[0]).0;
    let (k, n) = (p.ints[1] as usize, p.ints[2] as usize);
    let [t, b] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb02::mb02ed(typet, k, n, t.as_mut(), b.as_mut()))
}

fn mb02ed_fortran(p: &mut Problem) -> Status {
    let typet = pick(&TYPET, p.ints[0]).1;
    let (mut k, mut n) = (p.ints[1], p.ints[2]);
    let [t, b] = mats_of(p) else { unreachable!() };
    let mut nrhs = dim(if typet == b'R' { b.nrows() } else { b.ncols() });
    let (mut ldt, mut ldb, mut info) = (ld(t), ld(b), 0);
    let (ku, nu) = (k as usize, n as usize);
    let mut ldwork = dim(2 * (nu * ku * ku + (nu + 2) * ku) + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02ed_(&typet, &mut k, &mut n, &mut nrhs, t.as_ptr_mut(), &mut ldt, b.as_ptr_mut(), &mut ldb,
            dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    Status::from_info(info)
}

/// T is documented on exit only when NRHS > 0.
fn mb02ed_clean(p: &mut Problem) {
    let nrhs = if p.ints[0] == 0 { p.mats[1].nrows() } else { p.mats[1].ncols() };
    if nrhs == 0 {
        p.mats[0] = Mat::zeros(0, 0);
    }
}

/// K = 1, N = 9, column form: T must be 9 x 1 but has 8 rows: Rust "T", Fortran LDT < N*K (INFO = -6).
fn mb02ed_bad_t() -> Problem {
    Problem { mats: vec![ones(SHORT, 1), ones(BAD_N, 1)], ints: vec![1, 1, BAD_N as i32], ..Default::default() }
}

// ---- MB02CD: block Toeplitz Cholesky / inverse generator.
// mats = [T, G, R, L, CS (3(n-1)k x 1)]; ints = [job, typet, k, n] ----

const CD_JOB: [(mb02::Job, u8); 5] =
    [(mb02::Job::G, b'G'), (mb02::Job::R, b'R'), (mb02::Job::L, b'L'), (mb02::Job::A, b'A'), (mb02::Job::O, b'O')];

fn mb02cd_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let (job, col) = (rng.random_range(0..5), rng.random_bool(0.5));
    let k = rng.random_range(1..4);
    let n = (sz / k).max(1) + rng.random_range(0..2);
    let nk = n * k;
    let t = spd_toeplitz(k, n, col, rng);
    let g = if col { Mat::zeros(nk, 2 * k) } else { Mat::zeros(2 * k, nk) };
    let mats = vec![t, g, Mat::zeros(nk, nk), Mat::zeros(nk, nk), Mat::zeros(3 * n.saturating_sub(1) * k, 1)];
    Problem { mats, ints: vec![job, col as i32, k as i32, n as i32], ..Default::default() }
}

fn mb02cd_rust(p: &mut Problem) -> Status {
    let (job, typet) = (pick(&CD_JOB, p.ints[0]).0, pick(&TYPET, p.ints[1]).0);
    let (k, n) = (p.ints[2] as usize, p.ints[3] as usize);
    let r = mb02::mb02cd(job, typet, k, n, p.mats[0].as_mut());
    if let Ok(o) = &r {
        for (i, m) in [(1, &o.g), (2, &o.r), (3, &o.l)] {
            if let Some(m) = m {
                p.mats[i] = m.clone();
            }
        }
        put_col(&mut p.mats[4], &o.cs);
    }
    Status::from_result(&r)
}

fn mb02cd_fortran(p: &mut Problem) -> Status {
    let (job, typet) = (pick(&CD_JOB, p.ints[0]).1, pick(&TYPET, p.ints[1]).1);
    let (mut k, mut n) = (p.ints[2], p.ints[3]);
    let [t, g, r, l, cs] = mats_of(p) else { unreachable!() };
    let (mut ldt, mut ldg, mut ldr, mut ldl, mut lcs, mut info) = (ld(t), ld(g), ld(r), ld(l), dim(cs.nrows()), 0);
    let mut ldwork = dim(toeplitz_ldwork(k as usize, k as usize, n as usize, n as usize, 1));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut cs1 = [0.0];
    let csp = if cs.nrows() == 0 { cs1.as_mut_ptr() } else { cs.as_ptr_mut() };
    unsafe {
        ffi::mb02cd_(&job, &typet, &mut k, &mut n, t.as_ptr_mut(), &mut ldt, g.as_ptr_mut(), &mut ldg,
            r.as_ptr_mut(), &mut ldr, l.as_ptr_mut(), &mut ldl, csp, &mut lcs, dwork.as_mut_ptr(), &mut ldwork,
            &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// R and L are triangular (upper/lower R for row/column form, L opposite); other triangle unreferenced.
fn mb02cd_clean(p: &mut Problem) {
    let row = p.ints[1] == 0;
    keep_triangle(&mut p.mats[2], row);
    keep_triangle(&mut p.mats[3], !row);
}

// ---- MB02CX / MB02CY: generator reduction. Row form built here; the column form is its transpose. ----

const STRUCT: [(mb02::Struct, u8); 2] = [(mb02::Struct::Triangular, b'T'), (mb02::Struct::None, b'N')];

fn tr_if(m: Mat<f64>, col: bool) -> Mat<f64> {
    if col { m.transpose().to_owned() } else { m }
}

/// Row-form generator head: A (p x k, dominant upper triangle) and B (q x k, small), so A^T A - B^T B is s.p.d.
fn generator_head(p: usize, q: usize, k: usize, rng: &mut SmallRng) -> (Mat<f64>, Mat<f64>) {
    let mut a = random_mat(rng, p, k);
    for i in 0..k {
        a[(i, i)] = 2.0 + k as f64 + rng.random_range(0.0..1.0);
    }
    let b = random_mat(rng, q, k) * (0.5 / (q.max(1) as f64).sqrt());
    (a, b)
}

// MB02CX: mats = [A, B, CS (2k + min(k, q) x 1)]; ints = [typet]

fn mb02cx_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let col = rng.random_bool(0.5);
    let k = sz;
    let (p, q) = (k + rng.random_range(0..3), rng.random_range(0..=k + 2));
    let (a, b) = generator_head(p, q, k, rng);
    let cs = Mat::zeros(2 * k + k.min(q), 1);
    Problem { mats: vec![tr_if(a, col), tr_if(b, col), cs], ints: vec![col as i32], ..Default::default() }
}

fn mb02cx_rust(p: &mut Problem) -> Status {
    let typet = pick(&TYPET, p.ints[0]).0;
    let [a, b, cs] = mats_of(p) else { unreachable!() };
    let r = mb02::mb02cx(typet, a.as_mut(), b.as_mut());
    if let Ok(v) = &r {
        put_col(cs, v);
    }
    Status::from_result(&r)
}

fn mb02cx_fortran(p: &mut Problem) -> Status {
    let typet = pick(&TYPET, p.ints[0]).1;
    let [a, b, cs] = mats_of(p) else { unreachable!() };
    let row = typet == b'R';
    let (mut pp, mut k) = if row { (dim(a.nrows()), dim(a.ncols())) } else { (dim(a.ncols()), dim(a.nrows())) };
    let mut q = dim(if row { b.nrows() } else { b.ncols() });
    let (mut lda, mut ldb, mut lcs, mut info) = (ld(a), ld(b), dim(cs.nrows().max(1)), 0);
    let mut ldwork = dim(64 * (k as usize + 1));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut cs1 = [0.0];
    let csp = if cs.nrows() == 0 { cs1.as_mut_ptr() } else { cs.as_ptr_mut() };
    unsafe {
        ffi::mb02cx_(&typet, &mut pp, &mut q, &mut k, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, csp,
            &mut lcs, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    Status::from_info(info)
}

/// Only the upper (row form) / lower (column form) triangle of A is referenced and defined.
fn mb02cx_clean(p: &mut Problem) {
    keep_triangle(&mut p.mats[0], p.ints[0] == 0);
}

/// Row form with K = 9 > P = 8: Rust "K", Fortran INFO = -4.
fn mb02cx_bad_k() -> Problem {
    Problem { mats: vec![ones(SHORT, BAD_N), ones(2, BAD_N), ones(20, 1)], ints: vec![0], ..Default::default() }
}

// MB02CY: mats = [A (p x n), B (q x n), H (q x k), CS]; ints = [typet, struct]

fn mb02cy_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let (col, tri) = (rng.random_bool(0.5), rng.random_range(0..2));
    let k = sz / 2 + 1;
    let (p, q, n) = (k + rng.random_range(0..3), rng.random_range(0..=k + 2), sz + 1);
    // H and CS from MB02CX on a valid generator head, as MB02CY expects.
    let (mut h0, mut h) = generator_head(p, q, k, rng);
    let cs = mb02::mb02cx(mb02::TypeT::Row, h0.as_mut(), h.as_mut()).expect("s.p.d. generator head");
    let mut a = random_mat(rng, p, n);
    let mut b = random_mat(rng, q, n);
    if tri == 0 {
        // Trailing k x k block of A lower triangular, of B zero (STRUCT = 'T').
        for j in 0..k {
            for i in 0..p {
                if i < j || i >= k {
                    a[(i, n - k + j)] = 0.0;
                }
            }
            for i in 0..q {
                b[(i, n - k + j)] = 0.0;
            }
        }
    }
    let mut csm = Mat::zeros(cs.len(), 1);
    put_col(&mut csm, &cs);
    let mats = vec![tr_if(a, col), tr_if(b, col), tr_if(h, col), csm];
    Problem { mats, ints: vec![col as i32, tri], ..Default::default() }
}

fn mb02cy_rust(p: &mut Problem) -> Status {
    let (typet, strct) = (pick(&TYPET, p.ints[0]).0, pick(&STRUCT, p.ints[1]).0);
    let [a, b, h, cs] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb02::mb02cy(typet, strct, a.as_mut(), b.as_mut(), h.as_ref(), cs.col_as_slice(0)))
}

fn mb02cy_fortran(p: &mut Problem) -> Status {
    let (typet, strct) = (pick(&TYPET, p.ints[0]).1, pick(&STRUCT, p.ints[1]).1);
    let [a, b, h, cs] = mats_of(p) else { unreachable!() };
    let row = typet == b'R';
    let (mut pp, mut n) = if row { (dim(a.nrows()), dim(a.ncols())) } else { (dim(a.ncols()), dim(a.nrows())) };
    let (mut q, mut k) = if row { (dim(h.nrows()), dim(h.ncols())) } else { (dim(h.ncols()), dim(h.nrows())) };
    let (mut lda, mut ldb, mut ldh, mut lcs, mut info) = (ld(a), ld(b), ld(h), dim(cs.nrows()), 0);
    let mut ldwork = dim(64 * (n as usize + 1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02cy_(&typet, &strct, &mut pp, &mut q, &mut n, &mut k, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(),
            &mut ldb, h.as_ptr_mut(), &mut ldh, cs.as_ptr_mut(), &mut lcs, dwork.as_mut_ptr(), &mut ldwork,
            &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// Outputs are A and B.
fn mb02cy_clean(p: &mut Problem) {
    p.mats.truncate(2);
}

// ---- MB02CU / MB02CV: generator reduction with optional rank deficiency.
// Column orientation built here (A1 k x k lower, A2 k x (p-k), B k x q); TYPEG = 'R' uses the transposes. ----

const TYPEG_CU: [(mb02::Typeg, u8); 3] = [(mb02::Typeg::Deficient, b'D'), (mb02::Typeg::Column, b'C'), (mb02::Typeg::Row, b'R')];
const TYPEG_CV: [(mb02::TypeG, u8); 3] = [(mb02::TypeG::Deficient, b'D'), (mb02::TypeG::Col, b'C'), (mb02::TypeG::Row, b'R')];

/// Column generator head with A A^T - B B^T s.p.d.: dominant lower triangular A1, small B. Q >= K for 'D'.
fn cu_head(k: usize, typeg: i32, rng: &mut SmallRng) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let p = k + [0, 2][rng.random_range(0..2)];
    let q = if typeg == 0 { k + rng.random_range(0..3) } else { rng.random_range(0..=k + 2) };
    let mut a1 = random_mat(rng, k, k);
    keep_triangle(&mut a1, false);
    for i in 0..k {
        a1[(i, i)] = 2.0 + k as f64 + rng.random_range(0.0..1.0);
    }
    let a2 = random_mat(rng, k, p - k);
    let b = random_mat(rng, k, q) * (0.5 / (q.max(1) as f64).sqrt());
    (a1, a2, b)
}

fn cu_len(typeg: i32, k: usize, p_gt_k: bool) -> usize {
    match (typeg == 0, p_gt_k) {
        (true, false) => 3 * k,
        (true, true) => 5 * k,
        (false, false) => 4 * k,
        (false, true) => 6 * k,
    }
}

// MB02CU: mats = [A1, A2, B, CS]; scalars = [tol]; ints = [typeg, nb, rnk, ipvt (k entries, 0-based)...]

fn mb02cu_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let typeg = rng.random_range(0..3);
    let k = sz;
    let (a1, a2, b) = cu_head(k, typeg, rng);
    let row = typeg == 2;
    let cs = Mat::zeros(cu_len(typeg, k, a2.ncols() > 0), 1);
    let nb = [0, 1, 2, 4][rng.random_range(0..4)];
    let mut ints = vec![typeg, nb, -1];
    ints.extend(std::iter::repeat_n(-1, k));
    let tol = if rng.random_bool(0.5) { 0.0 } else { 1e-10 };
    Problem { mats: vec![tr_if(a1, row), tr_if(a2, row), tr_if(b, row), cs], scalars: vec![tol], ints }
}

fn mb02cu_rust(p: &mut Problem) -> Status {
    let typeg = pick(&TYPEG_CU, p.ints[0]).0;
    let (nb, tol) = (p.ints[1] as usize, p.scalars[0]);
    let [a1, a2, b, cs] = mats_of(p) else { unreachable!() };
    let r = mb02::mb02cu(typeg, nb, a1.as_mut(), a2.as_mut(), b.as_mut(), tol);
    if let Ok(o) = &r {
        put_col(cs, &o.cs);
        if let Some(rnk) = o.rnk {
            p.ints[2] = rnk as i32;
            for (i, v) in o.ipvt.iter().enumerate() {
                p.ints[3 + i] = *v as i32;
            }
        }
    }
    Status::from_result(&r)
}

fn mb02cu_fortran(p: &mut Problem) -> Status {
    let typeg = pick(&TYPEG_CU, p.ints[0]).1;
    let (mut nb, mut tol) = (p.ints[1], p.scalars[0]);
    let [a1, a2, b, cs] = mats_of(p) else { unreachable!() };
    let row = typeg == b'R';
    let k = a1.nrows();
    let (mut kk, mut pp) = (dim(k), dim(k + if row { a2.nrows() } else { a2.ncols() }));
    let mut q = dim(if row { b.nrows() } else { b.ncols() });
    let (mut lda1, mut lda2, mut ldb, mut rnk, mut info) = (ld(a1), ld(a2), ld(b), -1, 0);
    let mut ipvt = vec![0i32; k.max(1)];
    let mut ldwork = dim(4 * k * (nb.max(1) as usize + 4) + 4);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut cs1 = [0.0];
    let csp = if cs.nrows() == 0 { cs1.as_mut_ptr() } else { cs.as_ptr_mut() };
    unsafe {
        ffi::mb02cu_(&typeg, &mut kk, &mut pp, &mut q, &mut nb, a1.as_ptr_mut(), &mut lda1, a2.as_ptr_mut(), &mut lda2,
            b.as_ptr_mut(), &mut ldb, &mut rnk, ipvt.as_mut_ptr(), csp, &mut tol, dwork.as_mut_ptr(), &mut ldwork,
            &mut info, 1);
    }
    if info == 0 && typeg == b'D' {
        p.ints[2] = rnk;
        for i in 0..k {
            p.ints[3 + i] = ipvt[i] - 1;
        }
    }
    Status::from_info(info)
}

/// Type 'D' with Q = 1 < K = 2: Rust "Q", Fortran INFO = -3.
fn mb02cu_bad_q() -> Problem {
    Problem { mats: vec![ones(2, 2), ones(2, 0), ones(2, 1), Mat::zeros(6, 1)], scalars: vec![0.0], ints: vec![0, 0, -1, -1, -1] }
}

// MB02CV: mats = [F1, F2, G, A1, A2, B, CS] (CU outputs in A1..CS); ints = [typeg, struct, nb, rnk]

fn mb02cv_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let typeg = rng.random_range(0..3);
    let k = sz / 2 + 1;
    let n = sz + 1;
    let row = typeg == 2;
    let (a1, a2, b) = cu_head(k, typeg, rng);
    let (mut a1, mut a2, mut b) = (tr_if(a1, row), tr_if(a2, row), tr_if(b, row));
    let nb = if typeg == 0 { 0 } else { [0, 1, 2, 4][rng.random_range(0..4)] };
    let tg = pick(&TYPEG_CU, typeg).0;
    let o = mb02::mb02cu(tg, nb, a1.as_mut(), a2.as_mut(), b.as_mut(), 0.0).expect("s.p.d. generator head");
    let rnk = o.rnk.unwrap_or(k);
    let mut cs = Mat::zeros(o.cs.len(), 1);
    put_col(&mut cs, &o.cs);
    // STRUCT = 'T' (not for 'D'): last k rows of F1 upper triangular and of G zero.
    let strct = if typeg == 0 { 1 } else { rng.random_range(0..2) };
    let mut f1 = random_mat(rng, n, k);
    let f2 = random_mat(rng, n, if row { a2.nrows() } else { a2.ncols() });
    let mut g = random_mat(rng, n, if row { b.nrows() } else { b.ncols() });
    if strct == 0 {
        for j in 0..k {
            for i in n - k..n {
                if i - (n - k) > j {
                    f1[(i, j)] = 0.0;
                }
            }
        }
        for j in 0..g.ncols() {
            for i in n - k..n {
                g[(i, j)] = 0.0;
            }
        }
    }
    let mats = vec![tr_if(f1, row), tr_if(f2, row), tr_if(g, row), a1, a2, b, cs];
    Problem { mats, ints: vec![typeg, strct, nb as i32, rnk as i32], ..Default::default() }
}

fn mb02cv_rust(p: &mut Problem) -> Status {
    let (typeg, strct) = (pick(&TYPEG_CV, p.ints[0]).0, pick(&STRUCT, p.ints[1]).0);
    let (nb, rnk) = (p.ints[2] as usize, p.ints[3] as usize);
    let [f1, f2, g, a1, a2, b, cs] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb02::mb02cv(typeg, strct, nb, rnk, a1.as_ref(), a2.as_ref(), b.as_ref(), f1.as_mut(),
        f2.as_mut(), g.as_mut(), cs.col_as_slice(0)))
}

fn mb02cv_fortran(p: &mut Problem) -> Status {
    let (typeg, strct) = (pick(&TYPEG_CV, p.ints[0]).1, pick(&STRUCT, p.ints[1]).1);
    let (mut nb, mut rnk) = (p.ints[2], p.ints[3]);
    let [f1, f2, g, a1, a2, b, cs] = mats_of(p) else { unreachable!() };
    let row = typeg == b'R';
    let (k, n) = if row { (f1.nrows(), f1.ncols()) } else { (f1.ncols(), f1.nrows()) };
    let (mut kk, mut nn) = (dim(k), dim(n));
    let mut pp = dim(k + if row { f2.nrows() } else { f2.ncols() });
    let mut q = dim(if row { g.nrows() } else { g.ncols() });
    let (mut lda1, mut lda2, mut ldb, mut ldf1, mut ldf2, mut ldg, mut info) =
        (ld(a1), ld(a2), ld(b), ld(f1), ld(f2), ld(g), 0);
    let mut ldwork = dim((n + k) * (nb.max(1) as usize) + n + 4);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02cv_(&typeg, &strct, &mut kk, &mut nn, &mut pp, &mut q, &mut nb, &mut rnk, a1.as_ptr_mut(), &mut lda1,
            a2.as_ptr_mut(), &mut lda2, b.as_ptr_mut(), &mut ldb, f1.as_ptr_mut(), &mut ldf1, f2.as_ptr_mut(),
            &mut ldf2, g.as_ptr_mut(), &mut ldg, cs.as_ptr_mut(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// Outputs are F1, F2 and G.
fn mb02cv_clean(p: &mut Problem) {
    p.mats.truncate(3);
}

// ---- MB02DD: extend a block Toeplitz factorization by m blocks.
// mats = [TA, T, G, R, L, CS]; ints = [job, typet, k, m, n]. Inputs come from MB02CD (Rust) on the first n blocks. ----

const DD_JOB: [(mb02::DdJob, u8); 3] = [(mb02::DdJob::Generator, b'R'), (mb02::DdJob::All, b'A'), (mb02::DdJob::CholeskyOnly, b'O')];

fn mb02dd_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let (job, col) = (rng.random_range(0..3), rng.random_bool(0.5));
    let k = rng.random_range(1..4);
    let n = (sz / k / 2).max(1);
    let m = (sz / k).saturating_sub(n) + rng.random_range(0..2);
    let full = spd_toeplitz_row(k, n + m, rng);
    let mut t = full.as_ref().subcols(0, n * k).to_owned();
    let ta = full.as_ref().subcols(n * k, m * k).to_owned();
    let o = mb02::mb02cd(mb02::Job::A, mb02::TypeT::Row, k, n, t.as_mut()).expect("s.p.d. block Toeplitz");
    let (nk, mk) = (n * k, m * k);
    let mut g = Mat::zeros(2 * k, nk + mk);
    g.as_mut().subcols_mut(0, nk).copy_from(o.g.as_ref().unwrap());
    let mut r = Mat::zeros(nk + mk, mk);
    let rp = o.r.as_ref().unwrap();
    if mk > 0 {
        r.as_mut().submatrix_mut(k, 0, nk, k).copy_from(rp.as_ref().submatrix(0, nk - k, nk, k));
    }
    let mut cs = Mat::zeros(3 * (n + m - 1) * k, 1);
    put_col(&mut cs, &o.cs);
    let l = Mat::zeros(mk, nk + mk);
    let mats = [ta, t, g, r, l].into_iter().map(|x| tr_if(x, col)).chain([cs]).collect();
    Problem { mats, ints: vec![job, col as i32, k as i32, m as i32, n as i32], ..Default::default() }
}

fn mb02dd_rust(p: &mut Problem) -> Status {
    let (job, typet) = (pick(&DD_JOB, p.ints[0]).0, pick(&TYPET, p.ints[1]).0);
    let [k, m, n] = [2, 3, 4].map(|i| p.ints[i] as usize);
    let [ta, t, g, r, l, cs] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb02::mb02dd(job, typet, k, m, n, ta.as_mut(), t.as_ref(), g.as_mut(), r.as_mut(), l.as_mut(),
        cs.col_as_slice_mut(0)))
}

fn mb02dd_fortran(p: &mut Problem) -> Status {
    let (job, typet) = (pick(&DD_JOB, p.ints[0]).1, pick(&TYPET, p.ints[1]).1);
    let [mut k, mut m, mut n] = [2, 3, 4].map(|i| p.ints[i]);
    let [ta, t, g, r, l, cs] = mats_of(p) else { unreachable!() };
    let (mut ldta, mut ldt, mut ldg, mut ldr, mut ldl) = (ld(ta), ld(t), ld(g), ld(r), ld(l));
    let (mut lcs, mut info) = (dim(cs.nrows().max(1)), 0);
    let mut ldwork = dim(toeplitz_ldwork(k as usize, k as usize, (n + m) as usize, (n + m) as usize, 1));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut cs1 = [0.0];
    let csp = if cs.nrows() == 0 { cs1.as_mut_ptr() } else { cs.as_ptr_mut() };
    unsafe {
        ffi::mb02dd_(&job, &typet, &mut k, &mut m, &mut n, ta.as_ptr_mut(), &mut ldta, t.as_ptr_mut(), &mut ldt,
            g.as_ptr_mut(), &mut ldg, r.as_ptr_mut(), &mut ldr, l.as_ptr_mut(), &mut ldl, csp, &mut lcs,
            dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// R holds the last m*k columns (rows) of the upper (lower) Cholesky factor: zero its unreferenced part,
/// i.e. entries below the global diagonal, which is at row n*k + j of column j (row form). L likewise.
/// G and L are outputs only for the jobs that use them.
fn mb02dd_clean(p: &mut Problem) {
    let (job, col) = (p.ints[0], p.ints[1] == 1);
    let nk = (p.ints[2] * p.ints[4]) as usize;
    let row_form = |m: &mut Mat<f64>| if col { m.transpose().to_owned() } else { m.clone() };
    let mut r = row_form(&mut p.mats[3]);
    let big = r.nrows();
    crate::keep_band(&mut r, nk, big);
    let mut lm = row_form(&mut p.mats[4]);
    // Row form L is m*k x (n+m)k, lower: entry (i, j) defined for j <= nk + i.
    let big = lm.nrows();
    crate::keep_band(&mut lm, big, nk);
    p.mats[3] = r;
    p.mats[4] = lm;
    p.mats.remove(1);
    if job == 2 {
        p.mats[1] = Mat::zeros(0, 0);
    }
    if job != 1 {
        p.mats[3] = Mat::zeros(0, 0);
    }
}

// ---- MB02FD: incomplete Cholesky factor of an s.p.d. block Toeplitz matrix. mats = [T, R]; ints = [typet, k, n, s] ----
// Only P = 0 (a first call) is covered: P > 0 continues from the arrays of a previous call at shifted offsets.

fn mb02fd_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let col = rng.random_bool(0.5);
    let k = rng.random_range(1..4);
    let n = (sz / k).max(1);
    let s = rng.random_range(0..=n);
    let t = spd_toeplitz(k, n, col, rng);
    let r = tr_if(Mat::zeros(s * k, n * k), col);
    Problem { mats: vec![t, r], ints: vec![col as i32, k as i32, n as i32, s as i32], ..Default::default() }
}

fn mb02fd_rust(p: &mut Problem) -> Status {
    let typet = pick(&TYPET, p.ints[0]).0;
    let [k, n, s] = [1, 2, 3].map(|i| p.ints[i] as usize);
    let [t, r] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb02::mb02fd(typet, k, n, 0, s, t.as_mut(), r.as_mut()))
}

fn mb02fd_fortran(p: &mut Problem) -> Status {
    let typet = pick(&TYPET, p.ints[0]).1;
    let [mut k, mut n, mut s] = [1, 2, 3].map(|i| p.ints[i]);
    let [t, r] = mats_of(p) else { unreachable!() };
    let (mut p0, mut ldt, mut ldr, mut info) = (0, ld(t), ld(r), 0);
    let mut ldwork = dim(64 * ((n + 4) * k) as usize + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02fd_(&typet, &mut k, &mut n, &mut p0, &mut s, t.as_ptr_mut(), &mut ldt, r.as_ptr_mut(), &mut ldr,
            dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    Status::from_info(info)
}

/// R is upper (row form) / lower (column form) trapezoidal; the other part is not referenced.
/// T is documented on exit only when S > 0 (the routine returns at once for S = 0).
fn mb02fd_clean(p: &mut Problem) {
    keep_triangle(&mut p.mats[1], p.ints[0] == 0);
    if p.ints[3] == 0 {
        p.mats[0] = Mat::zeros(0, 0);
    }
}

/// S = 2 > N - P = 1: Rust "S", Fortran INFO = -5.
fn mb02fd_bad_s() -> Problem {
    Problem { mats: vec![ones(1, 1), Mat::zeros(2, 1)], ints: vec![0, 1, 1, 2], ..Default::default() }
}

// ---- MB02GD: Cholesky factor of a banded s.p.d. block Toeplitz matrix. mats = [T, RB]; ints = [typet, triu, k, n, nl, s] ----
// Only P = 0 (a first call) is covered: P > 0 continues from the preserved DWORK state of a previous call.

fn mb02gd_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let (col, tri) = (rng.random_bool(0.5), rng.random_range(0..2));
    let k = rng.random_range(1..4);
    let n = (sz / k).max(2);
    let nl = rng.random_range(if tri == 0 { 1 } else { 0 }..n.min(4));
    let s = rng.random_range(0..=n);
    let mut t = spd_toeplitz_row(k, nl + 1, rng);
    if tri == 0 {
        // TRIU = 'T': the last block of the first block row is lower triangular.
        for j in 0..k {
            for i in 0..j {
                t[(i, nl * k + j)] = 0.0;
            }
        }
    }
    let sizr = if tri == 0 { nl * k + 1 } else { (nl + 1) * k };
    let cols = if col { s * k } else { (nl + s).min(n) * k };
    let mats = vec![tr_if(t, col), Mat::zeros(sizr.max(1), cols)];
    Problem { mats, ints: vec![col as i32, tri, k as i32, n as i32, nl as i32, s as i32], ..Default::default() }
}

fn mb02gd_rust(p: &mut Problem) -> Status {
    let (typet, triu) = (pick(&TYPET, p.ints[0]).0, pick(&STRUCT, p.ints[1]).0);
    let [k, n, nl, s] = [2, 3, 4, 5].map(|i| p.ints[i] as usize);
    let [t, rb] = mats_of(p) else { unreachable!() };
    let mut state = mb02::Mb02gdState::default();
    Status::from_result(&mb02::mb02gd(typet, triu, k, n, nl, 0, s, t.as_mut(), rb.as_mut(), &mut state))
}

fn mb02gd_fortran(p: &mut Problem) -> Status {
    let (typet, triu) = (pick(&TYPET, p.ints[0]).1, pick(&STRUCT, p.ints[1]).1);
    let [mut k, mut n, mut nl, mut s] = [2, 3, 4, 5].map(|i| p.ints[i]);
    let [t, rb] = mats_of(p) else { unreachable!() };
    let (mut p0, mut ldt, mut ldrb, mut info) = (0, ld(t), ld(rb), 0);
    let lenr = ((nl + 1) * k) as usize;
    let mut ldwork = dim(4 * (1 + lenr * (k as usize + 1) + lenr * (n * k) as usize) + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02gd_(&typet, &triu, &mut k, &mut n, &mut nl, &mut p0, &mut s, t.as_ptr_mut(), &mut ldt, rb.as_ptr_mut(),
            &mut ldrb, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// T is documented on exit only when S > 0.
fn mb02gd_clean(p: &mut Problem) {
    if p.ints[5] == 0 {
        p.mats[0] = Mat::zeros(0, 0);
    }
}

/// NL = N = 2: Rust "NL", Fortran INFO = -5.
fn mb02gd_bad_nl() -> Problem {
    Problem { mats: vec![ones(1, 3), Mat::zeros(3, 2)], ints: vec![0, 1, 1, 2, 2, 1], ..Default::default() }
}

// ---- MB02HD: banded block Toeplitz T'T = R R'. mats = [TC, TR, RB]; ints = [triu, k, l, m, ml, n, nu, s] ----
// Only P = 0 is covered (P > 0 continues from preserved state). Square blocks (K = L) satisfy every ML/NU
// admissibility condition of the Fortran for any 0 <= ML < M, 0 <= NU < N.

fn mb02hd_make(sz: usize, rng: &mut SmallRng) -> Problem {
    let k = rng.random_range(1..4);
    let l = k;
    let n = (sz / l).max(1);
    let m = n + rng.random_range(0..3);
    // TRIU = 'T' with ML = 0 needs NU >= 1, hence N >= 2.
    let tri = if n < 2 { 1 } else { rng.random_range(0..2) };
    let ml = rng.random_range(0..m.min(4));
    let lo = if tri == 0 && ml == 0 { 1 } else { 0 };
    let nu = rng.random_range(lo..n.min(4));
    let mn = (m * k).min(n * l);
    let s = rng.random_range(0..=mn.div_ceil(l));
    let mut tc = random_mat(rng, (ml + 1) * k, l);
    let mut tr = random_mat(rng, k, nu * l);
    // A dominant diagonal block keeps T well conditioned.
    for i in 0..k {
        tc[(i, i)] += 4.0;
    }
    if tri == 0 {
        // TRIU = 'T': last block of TC upper triangular, of TR lower triangular.
        for j in 0..l {
            for i in 0..k {
                if i > j {
                    tc[(ml * k + i, j)] = 0.0;
                }
                if nu > 0 && i < j {
                    tr[(i, (nu - 1) * l + j)] = 0.0;
                }
            }
        }
    }
    let x = (ml + nu + 1).min(n);
    let sizr = if tri == 0 { ((ml + nu) * l + 1).min(n * l) } else { x * l };
    let rb = Mat::zeros(sizr.max(1), (s * l).min(mn));
    Problem { mats: vec![tc, tr, rb], ints: vec![tri, k as i32, l as i32, m as i32, ml as i32, n as i32, nu as i32, s as i32], ..Default::default() }
}

fn mb02hd_rust(p: &mut Problem) -> Status {
    let triu = pick(&STRUCT, p.ints[0]).0;
    let [k, l, m, ml, n, nu, s] = [1, 2, 3, 4, 5, 6, 7].map(|i| p.ints[i] as usize);
    let [tc, tr, rb] = mats_of(p) else { unreachable!() };
    let mut state = mb02::Mb02hdState::default();
    Status::from_result(&mb02::mb02hd(triu, k, l, m, ml, n, nu, 0, s, tc.as_ref(), tr.as_ref(), rb.as_mut(), &mut state))
}

fn mb02hd_fortran(p: &mut Problem) -> Status {
    let triu = pick(&STRUCT, p.ints[0]).1;
    let [mut k, mut l, mut m, mut ml, mut n, mut nu, mut s] = [1, 2, 3, 4, 5, 6, 7].map(|i| p.ints[i]);
    let [tc, tr, rb] = mats_of(p) else { unreachable!() };
    let (mut p0, mut ldtc, mut ldtr, mut ldrb, mut info) = (0, ld(tc), ld(tr), ld(rb), 0);
    let (ku, lu, x) = (k as usize, l as usize, (ml + nu + 1).min(n) as usize);
    let mut ldwork = dim(4 * (1 + x * lu * lu + (2 * nu as usize + 1) * lu * ku + 2 * x * lu * (ku + lu) + (6 + x) * lu) + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02hd_(&triu, &mut k, &mut l, &mut m, &mut ml, &mut n, &mut nu, &mut p0, &mut s, tc.as_ptr_mut(),
            &mut ldtc, tr.as_ptr_mut(), &mut ldtr, rb.as_ptr_mut(), &mut ldrb, dwork.as_mut_ptr(), &mut ldwork,
            &mut info, 1);
    }
    Status::from_info(info)
}

/// The output is RB.
fn mb02hd_clean(p: &mut Problem) {
    p.mats.drain(0..2);
}

/// ML = M = 2: Rust "ML", Fortran INFO = -5.
fn mb02hd_bad_ml() -> Problem {
    Problem { mats: vec![ones(3, 1), ones(1, 1), Mat::zeros(4, 1)], ints: vec![1, 1, 1, 2, 2, 2, 1, 1], ..Default::default() }
}
