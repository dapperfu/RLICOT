//! Comparison cases for group g18: sb03mu sb03mv sb03mw sb03mx sb03my sb03or sb03ov sb03oy sb06nd sb09md.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
//!
//! The small Lyapunov/Sylvester kernels report Fortran INFO = 1 ("perturbed")
//! as a flag in the Rust result, so both adapters return `Status::Ok` for it
//! and store the flag as the last entry of `Problem::ints`, which `compare`
//! checks exactly.

use super::*;
use crate::rng;
use rlicot::s::{sb03, sb06, sb09};

/// O(n^3) solvers: keep the largest benchmark well under a second.
const CUBIC_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "sb03mu", sizes: SCALAR_SIZES, make: sb03mu_make, rust: sb03mu_rust, fortran: sb03mu_fortran, ..Case::DEFAULT },
    Case { name: "sb03mv", sizes: SCALAR_SIZES, make: sb03mvw_make, rust: sb03mv_rust, fortran: sb03mv_fortran, clean: sb03mvw_clean, ..Case::DEFAULT },
    Case { name: "sb03mw", sizes: SCALAR_SIZES, make: sb03mvw_make, rust: sb03mw_rust, fortran: sb03mw_fortran, clean: sb03mvw_clean, ..Case::DEFAULT },
    // Lyapunov solutions amplify rounding by the equation's conditioning.
    Case { name: "sb03mx", sizes: CUBIC_SIZES, tol_k: 64.0, illegal: &[sb03mxy_bad_c as fn() -> Problem], make: sb03mx_make, rust: sb03mx_rust, fortran: sb03mx_fortran, ..Case::DEFAULT },
    Case { name: "sb03my", sizes: CUBIC_SIZES, tol_k: 64.0, illegal: &[sb03mxy_bad_c as fn() -> Problem], make: sb03my_make, rust: sb03my_rust, fortran: sb03my_fortran, ..Case::DEFAULT },
    Case { name: "sb03or", tol_k: 64.0, make: sb03or_make, rust: sb03or_rust, fortran: sb03or_fortran, ..Case::DEFAULT },
    Case { name: "sb03ov", sizes: SCALAR_SIZES, tol_k: 4.0, make: sb03ov_make, rust: sb03ov_rust, fortran: sb03ov_fortran, ..Case::DEFAULT },
    Case { name: "sb03oy", sizes: SCALAR_SIZES, tol_k: 16.0, make: sb03oy_make, rust: sb03oy_rust, fortran: sb03oy_fortran, clean: sb03oy_clean, ..Case::DEFAULT },
    // U accumulates n Householder updates over a random (non-orthogonal) input U; rounding grows faster than n*eps.
    Case { name: "sb06nd", sizes: CUBIC_SIZES, tol_k: 512.0, illegal: &[sb06nd_bad_u as fn() -> Problem], make: sb06nd_make, rust: sb06nd_rust, fortran: sb06nd_fortran, ..Case::DEFAULT },
    Case { name: "sb09md", illegal: &[sb09md_bad_h2 as fn() -> Problem], make: sb09md_make, rust: sb09md_rust, fortran: sb09md_fortran, ..Case::DEFAULT },
];

const UPLO2: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')];
const TRANS2: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];

/// Fortran LOGICAL (gfortran: 4-byte integer, 1 = true).
fn lg(b: bool) -> i32 {
    b as i32
}

fn info_flag(info: i32) -> (Status, i32) {
    if info == 1 { (Status::Ok, 1) } else { (Status::from_info(info), 0) }
}

/// Upper quasi-triangular n x n matrix in Schur canonical form: 1x1 blocks and
/// standardised 2x2 blocks [a b; c a] with b*c < 0. Eigenvalues lie in
/// Re in [-2, -0.5] (continuous) or the disk |z| < 0.9 (discrete), so the
/// Lyapunov/Sylvester equations below are well posed. Entries below the
/// subdiagonal are random garbage: the routines must not read them.
fn schur_mat(rng: &mut SmallRng, n: usize, discrete: bool) -> Mat<f64> {
    let mut a = random_mat(rng, n, n);
    for j in 0..n {
        for i in j + 1..n {
            if i == j + 1 {
                a[(i, j)] = 0.0;
            }
        }
        for i in 0..j {
            a[(i, j)] *= 0.5;
        }
    }
    let mut k = 0;
    while k < n {
        let re = if discrete { rng.random_range(-0.6..0.6) } else { rng.random_range(-2.0..-0.5) };
        if k + 1 < n && rng.random_bool(0.4) {
            let im: f64 = if discrete { rng.random_range(0.1..0.6) } else { rng.random_range(0.2..1.5) };
            let r: f64 = rng.random_range(0.5..2.0);
            a[(k, k)] = re;
            a[(k + 1, k + 1)] = re;
            a[(k, k + 1)] = im * r;
            a[(k + 1, k)] = -im / r;
            k += 2;
        } else {
            a[(k, k)] = if discrete { rng.random_range(-0.9..0.9) } else { re };
            k += 1;
        }
    }
    a
}

fn sym_mat(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let r = random_mat(rng, n, n);
    Mat::from_fn(n, n, |i, j| r[(i.min(j), i.max(j))])
}

// ---- SB03MU: small discrete Sylvester. mats = [TL, TR, B, X]; scalars = [scale, xnorm];
// ints = [ltranl, ltranr, isgn (0: +1, 1: -1), perturbed] ----

fn sb03mu_make(_: usize, rng: &mut SmallRng) -> Problem {
    let (n1, n2) = (rng.random_range(1..3), rng.random_range(1..3));
    let mut ints = modes(rng, &[2, 2, 2]);
    ints.push(0);
    let mats = vec![random_mat(rng, n1, n1), random_mat(rng, n2, n2), random_mat(rng, n1, n2), Mat::zeros(n1, n2)];
    Problem { mats, scalars: vec![0.0, 0.0], ints }
}

fn isgn_of(i: i32) -> i32 {
    if i == 0 { 1 } else { -1 }
}

fn sb03mu_rust(p: &mut Problem) -> Status {
    let (tl_t, tr_t, isgn) = (TRANS2[p.ints[0] as usize].0, TRANS2[p.ints[1] as usize].0, isgn_of(p.ints[2]));
    match sb03::sb03mu(tl_t, tr_t, isgn, p.mats[0].as_ref(), p.mats[1].as_ref(), p.mats[2].as_ref()) {
        Ok(s) => {
            p.mats[3] = s.x;
            p.scalars = vec![s.scale, s.xnorm];
            p.ints[3] = lg(s.perturbed);
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sb03mu_fortran(p: &mut Problem) -> Status {
    let (mut ltl, mut ltr, mut isgn) = (p.ints[0], p.ints[1], isgn_of(p.ints[2]));
    let [tl, tr, b, x] = mats_of(p) else { unreachable!() };
    let (mut n1, mut n2) = (dim(tl.nrows()), dim(tr.nrows()));
    let (mut ldtl, mut ldtr, mut ldb, mut ldx) = (ld(tl), ld(tr), ld(b), ld(x));
    let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
    unsafe {
        ffi::sb03mu_(&mut ltl, &mut ltr, &mut isgn, &mut n1, &mut n2, tl.as_ptr_mut(), &mut ldtl, tr.as_ptr_mut(), &mut ldtr,
            b.as_ptr_mut(), &mut ldb, &mut scale, x.as_ptr_mut(), &mut ldx, &mut xnorm, &mut info);
    }
    p.scalars = vec![scale, xnorm];
    let (st, flag) = info_flag(info);
    p.ints[3] = flag;
    st
}

// ---- SB03MV / SB03MW: 2x2 symmetric Lyapunov. mats = [T, B, X]; scalars = [scale, xnorm];
// ints = [ltran, uplo, perturbed] ----

fn sb03mvw_make(_: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2]);
    ints.push(0);
    // B: only the uplo triangle is read; the other triangle is garbage on purpose.
    Problem { mats: vec![random_mat(rng, 2, 2), random_mat(rng, 2, 2), Mat::zeros(2, 2)], scalars: vec![0.0, 0.0], ints }
}

type SmallFn = fn(Trans, Uplo, faer::MatRef<'_, f64>, faer::MatRef<'_, f64>) -> rlicot::error::Result<sb03::SmallSolution>;

fn sb03mvw_rust(p: &mut Problem, f: SmallFn) -> Status {
    let (t, u) = (TRANS2[p.ints[0] as usize].0, UPLO2[p.ints[1] as usize].0);
    match f(t, u, p.mats[0].as_ref(), p.mats[1].as_ref()) {
        Ok(s) => {
            p.mats[2] = s.x;
            p.scalars = vec![s.scale, s.xnorm];
            p.ints[2] = lg(s.perturbed);
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sb03mv_rust(p: &mut Problem) -> Status {
    sb03mvw_rust(p, sb03::sb03mv)
}

fn sb03mw_rust(p: &mut Problem) -> Status {
    sb03mvw_rust(p, sb03::sb03mw)
}

type SmallFfi = unsafe extern "C" fn(*mut i32, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut f64, *mut i32, *mut f64, *mut i32);

fn sb03mvw_fortran(p: &mut Problem, f: SmallFfi) -> Status {
    let (mut lt, mut lu) = (p.ints[0], lg(p.ints[1] == 0));
    let [t, b, x] = mats_of(p) else { unreachable!() };
    let (mut ldt, mut ldb, mut ldx) = (ld(t), ld(b), ld(x));
    let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
    unsafe {
        f(&mut lt, &mut lu, t.as_ptr_mut(), &mut ldt, b.as_ptr_mut(), &mut ldb, &mut scale, x.as_ptr_mut(), &mut ldx, &mut xnorm, &mut info);
    }
    p.scalars = vec![scale, xnorm];
    let (st, flag) = info_flag(info);
    p.ints[2] = flag;
    st
}

fn sb03mv_fortran(p: &mut Problem) -> Status {
    sb03mvw_fortran(p, ffi::sb03mv_)
}

fn sb03mw_fortran(p: &mut Problem) -> Status {
    sb03mvw_fortran(p, ffi::sb03mw_)
}

/// Fortran writes only the uplo triangle of X; Rust returns both. B is input only.
fn sb03mvw_clean(p: &mut Problem) {
    let upper = p.ints[1] == 0;
    keep_triangle(&mut p.mats[2], upper);
    p.mats[1] = Mat::zeros(0, 0);
}

// ---- SB03MX / SB03MY: Schur-form Lyapunov. mats = [A, C]; scalars = [scale]; ints = [trana, perturbed] ----

fn sb03mxy_make(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let ints = vec![rng.random_range(0..2), 0];
    Problem { mats: vec![schur_mat(rng, n, discrete), sym_mat(rng, n)], scalars: vec![0.0], ints }
}

fn sb03mx_make(n: usize, rng: &mut SmallRng) -> Problem {
    sb03mxy_make(n, rng, true)
}

fn sb03my_make(n: usize, rng: &mut SmallRng) -> Problem {
    sb03mxy_make(n, rng, false)
}

/// n = 9 but C has only 8 rows: Rust rejects C, Fortran sees LDC = 8 < N.
fn sb03mxy_bad_c() -> Problem {
    let mut r = rng(7);
    Problem { mats: vec![schur_mat(&mut r, 9, true), random_mat(&mut r, 8, 9)], scalars: vec![0.0], ints: vec![0, 0] }
}

fn sb03mx_rust(p: &mut Problem) -> Status {
    let t = TRANS2[p.ints[0] as usize].0;
    let [a, c] = mats_of(p) else { unreachable!() };
    match sb03::sb03mx(t, a.as_ref(), c.as_mut()) {
        Ok(r) => {
            p.scalars[0] = r.scale;
            p.ints[1] = lg(r.perturbed);
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sb03my_rust(p: &mut Problem) -> Status {
    let t = TRANS2[p.ints[0] as usize].0;
    let [a, c] = mats_of(p) else { unreachable!() };
    match sb03::sb03my(t, a.as_ref(), c.as_mut()) {
        Ok((scale, pert)) => {
            p.scalars[0] = scale;
            p.ints[1] = lg(pert);
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sb03mx_fortran(p: &mut Problem) -> Status {
    let t = TRANS2[p.ints[0] as usize].1;
    let [a, c] = mats_of(p) else { unreachable!() };
    let (mut n, mut lda, mut ldc) = (dim(a.nrows()), ld(a), ld(c));
    let (mut scale, mut info) = (0.0, 0);
    let mut dwork = vec![0.0; 2 * a.nrows().max(1)];
    unsafe {
        ffi::sb03mx_(&t, &mut n, a.as_ptr_mut(), &mut lda, c.as_ptr_mut(), &mut ldc, &mut scale, dwork.as_mut_ptr(), &mut info, 1);
    }
    p.scalars[0] = scale;
    let (st, flag) = info_flag(info);
    p.ints[1] = flag;
    st
}

fn sb03my_fortran(p: &mut Problem) -> Status {
    let t = TRANS2[p.ints[0] as usize].1;
    let [a, c] = mats_of(p) else { unreachable!() };
    let (mut n, mut lda, mut ldc) = (dim(a.nrows()), ld(a), ld(c));
    let (mut scale, mut info) = (0.0, 0);
    unsafe {
        ffi::sb03my_(&t, &mut n, a.as_ptr_mut(), &mut lda, c.as_ptr_mut(), &mut ldc, &mut scale, &mut info, 1);
    }
    p.scalars[0] = scale;
    let (st, flag) = info_flag(info);
    p.ints[1] = flag;
    st
}

// ---- SB03OR: Schur-form Sylvester with A of order 1 or 2. mats = [S, A, C]; scalars = [scale];
// ints = [discr, ltrans, perturbed] ----

fn sb03or_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = vec![rng.random_range(0..2), rng.random_range(0..2), 0];
    let discr = ints[0] == 1;
    let m = rng.random_range(1..3);
    // A's eigenvalues: inside |z| < 0.5 (discrete) or near -2 (continuous), so the
    // equation is far from singular given S's spectrum (see schur_mat).
    let a = if discr {
        Mat::from_fn(m, m, |_, _| rng.random_range(-0.25..0.25))
    } else {
        Mat::from_fn(m, m, |i, j| rng.random_range(-0.4..0.4) - if i == j { 2.0 } else { 0.0 })
    };
    Problem { mats: vec![schur_mat(rng, n, discr), a, random_mat(rng, n, m)], scalars: vec![0.0], ints }
}

fn sb03or_rust(p: &mut Problem) -> Status {
    let (discr, lt) = (p.ints[0] == 1, p.ints[1] == 1);
    let [s, a, c] = mats_of(p) else { unreachable!() };
    match sb03::sb03or(discr, lt, s.as_ref(), a.as_ref(), c.as_mut()) {
        Ok((scale, pert)) => {
            p.scalars[0] = scale;
            p.ints[2] = lg(pert);
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sb03or_fortran(p: &mut Problem) -> Status {
    let (mut discr, mut lt) = (p.ints[0], p.ints[1]);
    let [s, a, c] = mats_of(p) else { unreachable!() };
    let (mut n, mut m) = (dim(s.nrows()), dim(a.nrows()));
    let (mut lds, mut lda, mut ldc) = (ld(s), ld(a), ld(c));
    let (mut scale, mut info) = (0.0, 0);
    unsafe {
        ffi::sb03or_(&mut discr, &mut lt, &mut n, &mut m, s.as_ptr_mut(), &mut lds, a.as_ptr_mut(), &mut lda, c.as_ptr_mut(), &mut ldc,
            &mut scale, &mut info);
    }
    p.scalars[0] = scale;
    let (st, flag) = info_flag(info);
    p.ints[2] = flag;
    st
}

// ---- SB03OV: complex rotation. scalars = [a_re, a_im, b, c_re, c_im, s] ----

fn sb03ov_make(_: usize, rng: &mut SmallRng) -> Problem {
    let mut v: Vec<f64> = (0..3).map(|_| rng.random_range(-10.0..10.0)).collect();
    if rng.random_bool(0.1) {
        v = vec![0.0; 3];
    }
    v.extend([0.0; 3]);
    Problem { scalars: v, ..Default::default() }
}

fn sb03ov_rust(p: &mut Problem) -> Status {
    let mut a = [p.scalars[0], p.scalars[1]];
    let (c, s) = sb03::sb03ov(&mut a, p.scalars[2]);
    p.scalars = vec![a[0], a[1], p.scalars[2], c[0], c[1], s];
    Status::Ok
}

fn sb03ov_fortran(p: &mut Problem) -> Status {
    let mut a = [p.scalars[0], p.scalars[1]];
    let (mut b, mut c, mut s) = (p.scalars[2], [0.0; 2], 0.0);
    unsafe { ffi::sb03ov_(a.as_mut_ptr(), &mut b, c.as_mut_ptr(), &mut s) };
    p.scalars = vec![a[0], a[1], b, c[0], c[1], s];
    Status::Ok
}

// ---- SB03OY: 2x2 Cholesky-factor Lyapunov. mats = [S, R, A]; scalars = [scale];
// ints = [discr, ltrans, isgn (0: +1, 1: -1), ok, perturbed] ----

fn sb03oy_make(_: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2, 2]);
    ints.extend([0, 0]);
    let (discr, isgn) = (ints[0] == 1, isgn_of(ints[2]));
    // Complex pair alpha +- i*omega, chosen to satisfy the stability condition
    // (INFO = 2 otherwise); ~10% violate it on purpose, ~5% have real eigenvalues.
    let (mut alpha, omega): (f64, f64) = if discr {
        let rad: f64 = if isgn == 1 { rng.random_range(0.1..0.9) } else { rng.random_range(1.2..3.0) };
        let th: f64 = rng.random_range(0.2..2.9);
        (rad * th.cos(), rad * th.sin())
    } else {
        (-(isgn as f64) * rng.random_range(0.2..2.0), rng.random_range(0.2..2.0))
    };
    if rng.random_bool(0.1) {
        alpha = if discr { 2.0 * alpha.signum() * (1.0 + alpha.abs()) } else { -alpha };
    }
    let real = rng.random_bool(0.05);
    let r: f64 = rng.random_range(0.5..2.0);
    let (b, c) = if real { (omega * r, omega / r) } else { (omega * r, -omega / r) };
    let th: f64 = rng.random_range(0.0..std::f64::consts::PI);
    let (cs, sn) = (th.cos(), th.sin());
    let q = Mat::from_fn(2, 2, |i, j| [[cs, -sn], [sn, cs]][i][j]);
    let s0 = Mat::from_fn(2, 2, |i, j| [[alpha, b], [c, alpha]][i][j]);
    let s = &q * &s0 * q.transpose();
    let mut rr = random_mat(rng, 2, 2);
    rr[(1, 0)] = 7.0; // not referenced
    Problem { mats: vec![s, rr, Mat::zeros(2, 2)], scalars: vec![0.0], ints }
}

fn sb03oy_rust(p: &mut Problem) -> Status {
    let (discr, lt, isgn) = (p.ints[0] == 1, TRANS2[p.ints[1] as usize].0, isgn_of(p.ints[2]));
    let [s, r, a] = mats_of(p) else { unreachable!() };
    match sb03::sb03oy(discr, lt, isgn, s.as_mut(), r.as_mut()) {
        Ok(o) => {
            *a = o.a;
            p.scalars[0] = o.scale;
            p.ints[3] = 1;
            p.ints[4] = lg(o.perturbed);
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sb03oy_fortran(p: &mut Problem) -> Status {
    let (mut discr, mut lt, mut isgn) = (p.ints[0], p.ints[1], isgn_of(p.ints[2]));
    let [s, r, a] = mats_of(p) else { unreachable!() };
    let (mut lds, mut ldr, mut lda) = (ld(s), ld(r), ld(a));
    let (mut scale, mut info) = (0.0, 0);
    unsafe {
        ffi::sb03oy_(&mut discr, &mut lt, &mut isgn, s.as_ptr_mut(), &mut lds, r.as_ptr_mut(), &mut ldr, a.as_ptr_mut(), &mut lda,
            &mut scale, &mut info);
    }
    p.scalars[0] = scale;
    let (st, flag) = info_flag(info);
    if st == Status::Ok {
        p.ints[3] = 1;
    }
    p.ints[4] = flag;
    st
}

/// Outputs are undefined on error (ints[3] = 0); R(2,1) is not referenced and
/// A is upper triangular.
fn sb03oy_clean(p: &mut Problem) {
    if p.ints[3] == 0 {
        p.mats.clear();
        p.scalars.clear();
        return;
    }
    p.mats[1][(1, 0)] = 0.0;
    p.mats[2][(1, 0)] = 0.0;
}

// ---- SB06ND: deadbeat feedback. mats = [A, B, U, F]; ints = kstair ----

/// A staircase pair with triangular stairs of width <= m, as AB01OD (STAGES = 'A') produces:
/// B = [B1; 0] with B1 (k1 x m) upper trapezoidal, block (i, i-1) of A upper trapezoidal
/// and zero further below; rows past ncont are uncontrollable (zero left of ncont).
fn sb06nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = rng.random_range(1..4).min(n.max(1));
    let ncont = if n > 2 && rng.random_bool(0.3) { n - 1 } else { n };
    let mut kstair = Vec::new();
    let mut left = ncont;
    let mut w = m;
    while left > 0 {
        let k = w.min(left);
        kstair.push(k);
        left -= k;
        if w > 1 && rng.random_bool(0.2) {
            w -= 1;
        }
    }
    let mut a = random_mat(rng, n, n);
    let mut b = random_mat(rng, n, m);
    let starts: Vec<usize> = kstair.iter().scan(0, |s, &k| { let r = *s; *s += k; Some(r) }).collect();
    for i in 0..n {
        for j in 0..m {
            if i >= kstair[0] || i > j {
                b[(i, j)] = 0.0;
            }
        }
    }
    for (bi, &r0) in starts.iter().enumerate().skip(1) {
        let c0 = starts[bi - 1];
        for i in r0..r0 + kstair[bi] {
            for j in 0..r0 {
                if j < c0 || (i - r0) > (j - c0) {
                    a[(i, j)] = 0.0;
                }
            }
        }
    }
    for i in ncont..n {
        for j in 0..ncont {
            a[(i, j)] = 0.0;
        }
    }
    let ints = kstair.iter().map(|&k| k as i32).collect();
    Problem { mats: vec![a, b, random_mat(rng, n, n), Mat::zeros(m, n)], ints, ..Default::default() }
}

/// n = 9, U with only 8 rows: Rust rejects U, Fortran sees LDU = 8 < N.
fn sb06nd_bad_u() -> Problem {
    let mut r = rng(3);
    Problem {
        mats: vec![random_mat(&mut r, 9, 9), random_mat(&mut r, 9, 1), random_mat(&mut r, 8, 9), Mat::zeros(1, 9)],
        ints: vec![1],
        ..Default::default()
    }
}

fn sb06nd_rust(p: &mut Problem) -> Status {
    let kstair: Vec<usize> = p.ints.iter().map(|&k| k as usize).collect();
    let [a, b, u, f] = mats_of(p) else { unreachable!() };
    Status::from_result(&sb06::sb06nd(a.as_mut(), b.as_mut(), &kstair, u.as_mut(), f.as_mut()))
}

fn sb06nd_fortran(p: &mut Problem) -> Status {
    let mut kstair = p.ints.clone();
    let mut kmax = dim(kstair.len());
    let [a, b, u, f] = mats_of(p) else { unreachable!() };
    let (mut n, mut m) = (dim(a.nrows()), dim(b.ncols()));
    let (mut lda, mut ldb, mut ldu, mut ldf, mut info) = (ld(a), ld(b), ld(u), ld(f), 0);
    let mut dwork = vec![0.0; 2 * a.nrows().max(1)];
    unsafe {
        ffi::sb06nd_(&mut n, &mut m, &mut kmax, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, kstair.as_mut_ptr(), u.as_ptr_mut(),
            &mut ldu, f.as_ptr_mut(), &mut ldf, dwork.as_mut_ptr(), &mut info);
    }
    Status::from_info(info)
}

// ---- SB09MD: sequence closeness. mats = [H1, H2, SS, SE, PRE]; scalars = [tol]; ints = [n, nb] ----

fn sb09md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (nc, nb, ns) = (n, rng.random_range(1..4), n / 4 + 1);
    let tol = if rng.random_bool(0.3) { 0.0 } else { 10f64.powi(rng.random_range(-12..-2)) };
    let big = rng.random_bool(0.1);
    let mut h1 = random_mat(rng, nc, ns * nb);
    let mut h2 = Mat::from_fn(nc, ns * nb, |i, j| h1[(i, j)] + 1e-3 * rng.random_range(-1.0..1.0));
    if nc > 0 && rng.random_bool(0.2) {
        // Tiny rows exercise the "SS <= TOLER" branch.
        for j in 0..ns * nb {
            h1[(0, j)] *= 1e-14;
            h2[(0, j)] *= 1e-14;
        }
    }
    if big && nc > 0 {
        // An entry above 1/TOLER exercises the overflow branch.
        h1[(nc - 1, 0)] = 2.0 / tol.max(f64::EPSILON).max(1e-12);
    }
    let z = || Mat::zeros(nc, nb);
    Problem { mats: vec![h1, h2, z(), z(), z()], scalars: vec![tol], ints: vec![ns as i32, nb as i32] }
}

/// NC = 9 but H2 has only 8 rows: Rust rejects H2, Fortran sees LDH2 = 8 < NC.
fn sb09md_bad_h2() -> Problem {
    let mut r = rng(5);
    let z = || Mat::zeros(9, 1);
    Problem { mats: vec![random_mat(&mut r, 9, 2), random_mat(&mut r, 8, 2), z(), z(), z()], scalars: vec![0.0], ints: vec![2, 1] }
}

fn sb09md_rust(p: &mut Problem) -> Status {
    let (ns, nb) = (p.ints[0] as usize, p.ints[1] as usize);
    match sb09::sb09md(ns, nb, p.mats[0].as_ref(), p.mats[1].as_ref(), p.scalars[0]) {
        Ok((ss, se, pre)) => {
            p.mats[2] = ss;
            p.mats[3] = se;
            p.mats[4] = pre;
            Status::Ok
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sb09md_fortran(p: &mut Problem) -> Status {
    let (mut ns, mut nb, mut tol) = (p.ints[0], p.ints[1], p.scalars[0]);
    let [h1, h2, ss, se, pre] = mats_of(p) else { unreachable!() };
    let mut nc = dim(h1.nrows());
    let (mut l1, mut l2, mut l3, mut l4, mut l5, mut info) = (ld(h1), ld(h2), ld(ss), ld(se), ld(pre), 0);
    unsafe {
        ffi::sb09md_(&mut ns, &mut nc, &mut nb, h1.as_ptr_mut(), &mut l1, h2.as_ptr_mut(), &mut l2, ss.as_ptr_mut(), &mut l3,
            se.as_ptr_mut(), &mut l4, pre.as_ptr_mut(), &mut l5, &mut tol, &mut info);
    }
    Status::from_info(info)
}
