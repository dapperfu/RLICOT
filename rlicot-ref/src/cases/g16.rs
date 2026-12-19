//! Comparison cases for group g16: sb01bx sb01by sb01md sb02cx sb02md sb02mr sb02ms sb02mu sb02mv.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::{sb01, sb02};

/// Purpose: Rust-vs-Fortran comparison cases for the SB01/SB02 routines of group g16.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "sb02cx", sizes: SCALAR_SIZES, make: eig_make, rust: sb02cx_rust, fortran: sb02cx_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb02mr", sizes: SCALAR_SIZES, make: eig_make, rust: sb02mr_rust, fortran: sb02mr_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb02ms", sizes: SCALAR_SIZES, make: eig_make, rust: sb02ms_rust, fortran: sb02ms_fortran, bitwise: true,
        known_mismatch: Some("sb02ms uses f64::hypot where SB02MS uses DLAPY2; on the unit circle (e.g. cos t, sin t) they round differently, so |lambda| >= 1 flips (seed 18)"),
        ..Case::DEFAULT },
    Case { name: "sb02mv", sizes: SCALAR_SIZES, make: eig_make, rust: sb02mv_rust, fortran: sb02mv_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb01bx", make: sb01bx_make, rust: sb01bx_rust, fortran: sb01bx_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb01by", sizes: SCALAR_SIZES, make: sb01by_make, rust: sb01by_rust, fortran: sb01by_fortran, clean: sb01by_clean, ..Case::DEFAULT },
    Case { name: "sb01md", sizes: SB01MD_SIZES, illegal: &[sb01md_bad_n as fn() -> Problem], make: sb01md_make, rust: sb01md_rust, fortran: sb01md_fortran, ..Case::DEFAULT },
    Case { name: "sb02mu", sizes: RICCATI_SIZES, illegal: &[sb02mu_bad_g as fn() -> Problem], make: sb02mu_make, rust: sb02mu_rust, fortran: sb02mu_fortran, tol_k: 16.0, ..Case::DEFAULT },
    // X inherits the conditioning of U11 and of the 2n eigenproblem (random A up to n = 128):
    // observed Rust/Fortran gaps reach ~1e4 * n * eps * max|X|.
    Case { name: "sb02md", sizes: RICCATI_SIZES, illegal: &[sb02md_bad_g as fn() -> Problem], make: sb02md_make, rust: sb02md_rust, fortran: sb02md_fortran, clean: sb02md_clean, tol_k: 2e4, ..Case::DEFAULT },
];

// ---- SB02CX, SB02MR, SB02MS, SB02MV: eigenvalue selectors. scalars = [reig, ieig]; ints = [result] ----

/// Random eigenvalue; a third of the draws sit on a selector boundary (axis, unit circle, 100*eps).
fn eig_make(_: usize, rng: &mut SmallRng) -> Problem {
    let (re, im): (f64, f64) = match rng.random_range(0..6) {
        0 => (0.0, rng.random_range(-2.0..2.0)),
        1 => {
            let t: f64 = rng.random_range(0.0..std::f64::consts::TAU);
            (t.cos(), t.sin())
        }
        2 => ([-100.0, 99.0, 101.0, 100.0][rng.random_range(0..4)] * f64::EPSILON, 0.0),
        _ => (rng.random_range(-3.0..3.0), rng.random_range(-3.0..3.0)),
    };
    Problem { scalars: vec![re, im], ints: vec![-1], ..Default::default() }
}

type Selector = unsafe extern "C" fn(*mut f64, *mut f64) -> i32;

fn select_fortran(p: &mut Problem, f: Selector) -> Status {
    let [mut re, mut im] = p.scalars[..] else { unreachable!() };
    p.ints[0] = (unsafe { f(&mut re, &mut im) } != 0) as i32;
    Status::Ok
}

fn select_rust(p: &mut Problem, f: fn(f64, f64) -> bool) -> Status {
    p.ints[0] = f(p.scalars[0], p.scalars[1]) as i32;
    Status::Ok
}

fn sb02cx_rust(p: &mut Problem) -> Status {
    select_rust(p, sb02::sb02cx)
}
fn sb02cx_fortran(p: &mut Problem) -> Status {
    select_fortran(p, ffi::sb02cx_)
}
fn sb02mr_rust(p: &mut Problem) -> Status {
    select_rust(p, sb02::sb02mr)
}
fn sb02mr_fortran(p: &mut Problem) -> Status {
    select_fortran(p, ffi::sb02mr_)
}
fn sb02ms_rust(p: &mut Problem) -> Status {
    select_rust(p, sb02::sb02ms)
}
fn sb02ms_fortran(p: &mut Problem) -> Status {
    select_fortran(p, ffi::sb02ms_)
}
fn sb02mv_rust(p: &mut Problem) -> Status {
    select_rust(p, sb02::sb02mv)
}
fn sb02mv_fortran(p: &mut Problem) -> Status {
    select_fortran(p, ffi::sb02mv_)
}

// ---- SB01BX: nearest eigenvalue moved last. mats = [WR, WI] (n x 1); scalars = [xr, xi, s, p]; ints = [reig] ----

fn sb01bx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let reig = rng.random_bool(0.5);
    let n = if reig { n.max(1) } else { 2 * (n / 2).max(1) };
    let mut wr = random_mat(rng, n, 1);
    let mut wi = Mat::zeros(n, 1);
    if !reig {
        for k in (0..n).step_by(2) {
            let im: f64 = rng.random_range(0.0..1.0);
            wr[(k + 1, 0)] = wr[(k, 0)];
            wi[(k, 0)] = im;
            wi[(k + 1, 0)] = -im;
        }
    }
    // Duplicate an entry now and then, so the earliest-index tie rule is exercised.
    if n >= 4 && rng.random_bool(0.3) {
        for r in 0..2 {
            wr[(n - 2 + r, 0)] = wr[(r, 0)];
            wi[(n - 2 + r, 0)] = wi[(r, 0)];
        }
    }
    Problem {
        mats: vec![wr, wi],
        scalars: vec![rng.random_range(-1.0..1.0), rng.random_range(0.0..1.0), 0.0, 0.0],
        ints: vec![reig as i32],
    }
}

fn sb01bx_rust(p: &mut Problem) -> Status {
    let (xr, xi) = (p.scalars[0], p.scalars[1]);
    let [wr, wi] = &mut p.mats[..] else { unreachable!() };
    let wi = if p.ints[0] != 0 { None } else { Some(wi.as_mut().col_mut(0)) };
    let r = sb01::sb01bx(xr, xi, wr.as_mut().col_mut(0), wi);
    if let Ok((s, q)) = r {
        p.scalars[2] = s;
        p.scalars[3] = q;
    }
    Status::from_result(&r)
}

fn sb01bx_fortran(p: &mut Problem) -> Status {
    let [mut xr, mut xi, mut s, mut q] = p.scalars[..] else { unreachable!() };
    let mut reig = p.ints[0];
    let [wr, wi] = &mut p.mats[..] else { unreachable!() };
    let mut n = dim(wr.nrows());
    unsafe { ffi::sb01bx_(&mut reig, &mut n, &mut xr, &mut xi, wr.as_ptr_mut(), wi.as_ptr_mut(), &mut s, &mut q) };
    p.scalars[2] = s;
    p.scalars[3] = q;
    Status::Ok
}

// ---- SB01BY: pole placement for n = 1 or 2. mats = [A (n x n), B (n x m), F (m x n)]; scalars = [s, p, tol] ----
// SB01BY declares A(N,*), B(N,*), F(M,*) without leading dimensions, so the
// Fortran side copies them into contiguous buffers.

fn sb01by_make(_: usize, rng: &mut SmallRng) -> Problem {
    let n = rng.random_range(1..=2);
    let m = rng.random_range(1..=4);
    let mut b = random_mat(rng, n, m);
    match rng.random_range(0..8) {
        // Zero B: uncontrollable (INFO = 1).
        0 => b.fill(0.0),
        // Rank-one B: the rank-one branch, sometimes uncontrollable.
        1 if n == 2 => {
            let k: f64 = rng.random_range(-2.0..2.0);
            for j in 0..m {
                b[(1, j)] = k * b[(0, j)];
            }
        }
        _ => {}
    }
    Problem {
        mats: vec![random_mat(rng, n, n), b, Mat::zeros(m, n)],
        scalars: vec![rng.random_range(-3.0..3.0), rng.random_range(-3.0..3.0), 1e-10],
        ..Default::default()
    }
}

fn sb01by_rust(p: &mut Problem) -> Status {
    let [s, q, tol] = p.scalars[..] else { unreachable!() };
    let [a, b, f] = &mut p.mats[..] else { unreachable!() };
    let r = sb01::sb01by(s, q, a.as_mut(), b.as_mut(), tol);
    if let Ok(x) = &r {
        f.copy_from(x);
    }
    Status::from_result(&r)
}

fn packed(a: &Mat<f64>) -> Vec<f64> {
    (0..a.ncols()).flat_map(|j| (0..a.nrows()).map(move |i| a[(i, j)])).collect()
}

fn sb01by_fortran(p: &mut Problem) -> Status {
    let [mut s, mut q, mut tol] = p.scalars[..] else { unreachable!() };
    let (n, m) = (p.mats[0].nrows(), p.mats[1].ncols());
    let (mut a, mut b, mut f) = (packed(&p.mats[0]), packed(&p.mats[1]), vec![0.0; m * n]);
    let (mut ni, mut mi, mut info) = (dim(n), dim(m), 0);
    let mut dwork = vec![0.0; m];
    unsafe {
        ffi::sb01by_(&mut ni, &mut mi, &mut s, &mut q, a.as_mut_ptr(), b.as_mut_ptr(), f.as_mut_ptr(), &mut tol, dwork.as_mut_ptr(), &mut info);
    }
    // F is the feedback only on success; on INFO = 1 it holds a rotation the Rust API does not return.
    if info == 0 {
        p.mats[2] = Mat::from_fn(m, n, |i, j| f[i + j * m]);
    }
    Status::from_info(info)
}

/// A and B hold no useful information on exit; only F is compared.
fn sb01by_clean(p: &mut Problem) {
    p.mats.drain(0..2);
}

// ---- SB01MD: single-input pole assignment.
// mats = [A (nc x nc), B (nc x 1), WR, WI (nc x 1), Z (n x n), G (nc x 1)] ----

/// Pole placement amplifies rounding sharply with the order; keep orders moderate.
const SB01MD_SIZES: &[usize] = &[4, 8, 16];

fn sb01md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let nc = n.min(16);
    let nz = nc + rng.random_range(0..3);
    // AB01MD canonical form: A upper Hessenberg with nonzero subdiagonal, B = b1 e1.
    let mut a = random_mat(rng, nc, nc);
    for j in 0..nc {
        for i in j + 2..nc {
            a[(i, j)] = 0.0;
        }
        if j + 1 < nc {
            a[(j + 1, j)] = rng.random_range(0.5..1.5);
        }
    }
    let mut b = Mat::zeros(nc, 1);
    if nc > 0 && !rng.random_bool(0.1) {
        b[(0, 0)] = rng.random_range(0.5..2.0);
    }
    let (mut wr, mut wi) = (Mat::zeros(nc, 1), Mat::zeros(nc, 1));
    let mut k = 0;
    while k < nc {
        let re: f64 = rng.random_range(-2.0..-0.1);
        if k + 1 < nc && rng.random_bool(0.4) {
            let im: f64 = rng.random_range(0.1..1.0);
            wr[(k, 0)] = re;
            wr[(k + 1, 0)] = re;
            wi[(k, 0)] = im;
            wi[(k + 1, 0)] = -im;
            k += 2;
        } else {
            wr[(k, 0)] = re;
            k += 1;
        }
    }
    let z = random_mat(rng, nz, nz);
    Problem { mats: vec![a, b, wr, wi, z, Mat::zeros(nc, 1)], ..Default::default() }
}

fn sb01md_rust(p: &mut Problem) -> Status {
    let [a, b, wr, wi, z, g] = &mut p.mats[..] else { unreachable!() };
    let (wr, wi) = (wr.col_as_slice(0).to_vec(), wi.col_as_slice(0).to_vec());
    let r = sb01::sb01md(a.as_mut(), b.as_mut().col_mut(0), &wr, &wi, z.as_mut());
    if let Ok(x) = &r {
        g.col_as_slice_mut(0).copy_from_slice(x);
    }
    Status::from_result(&r)
}

fn sb01md_fortran(p: &mut Problem) -> Status {
    let [a, b, wr, wi, z, g] = &mut p.mats[..] else { unreachable!() };
    let (mut nc, mut n, mut lda, mut ldz, mut info) = (dim(a.nrows()), dim(z.nrows()), ld(a), ld(z), 0);
    let mut dwork = vec![0.0; 3 * a.nrows().max(1)];
    unsafe {
        ffi::sb01md_(&mut nc, &mut n, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), wr.as_ptr_mut(), wi.as_ptr_mut(),
            z.as_ptr_mut(), &mut ldz, g.as_ptr_mut(), dwork.as_mut_ptr(), &mut info);
    }
    Status::from_info(info)
}

/// N = 8 < NCONT = 9: Rust "N", Fortran INFO = -2.
fn sb01md_bad_n() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, 1), ones(BAD_N, 1), Mat::zeros(BAD_N, 1), ones(SHORT, SHORT), Mat::zeros(BAD_N, 1)],
        ..Default::default()
    }
}

// ---- SB02MU / SB02MD shared inputs: A, G = B B', Q = C'C + I/10; the unreferenced triangle holds garbage ----

const HINV: [(sb02::Hinv, u8); 2] = [(sb02::Hinv::Direct, b'D'), (sb02::Hinv::Inverse, b'I')];
const RICCATI_SIZES: &[usize] = &[4, 16, 64, 128];

fn riccati_mats(n: usize, rng: &mut SmallRng, upper: bool) -> Vec<Mat<f64>> {
    let m = n / 2 + 1;
    let a = random_mat(rng, n, n);
    let b = random_mat(rng, n, m);
    let c = random_mat(rng, m, n);
    let mut g: Mat<f64> = &b * b.transpose();
    let mut q: Mat<f64> = c.transpose() * &c;
    for i in 0..n {
        q[(i, i)] += 0.1;
    }
    for j in 0..n {
        for i in 0..n {
            if (i < j && !upper) || (i > j && upper) {
                g[(i, j)] = 99.0;
                q[(i, j)] = -99.0;
            }
        }
    }
    vec![a, g, q]
}

// ---- SB02MU: Hamiltonian / symplectic matrix. mats = [A, G, Q, S (2n x 2n)]; scalars = [rconda]; ints = [dico, hinv, uplo] ----

fn sb02mu_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2, 2]);
    let mut mats = riccati_mats(n, rng, ints[2] == 0);
    mats.push(Mat::zeros(2 * n, 2 * n));
    Problem { mats, scalars: vec![-1.0], ints }
}

fn sb02mu_rust(p: &mut Problem) -> Status {
    let (dico, hinv, uplo) = (pick(&DICO, p.ints[0]).0, pick(&HINV, p.ints[1]).0, pick(&UPLO, p.ints[2]).0);
    let [a, g, q, s] = &mut p.mats[..] else { unreachable!() };
    let r = sb02::sb02mu(dico, hinv, uplo, a.as_mut(), g.as_ref(), q.as_ref());
    if let Ok((x, rc)) = &r {
        s.copy_from(x);
        p.scalars[0] = rc.unwrap_or(-1.0);
    }
    Status::from_result(&r)
}

fn sb02mu_fortran(p: &mut Problem) -> Status {
    let (dico, hinv, uplo) = (pick(&DICO, p.ints[0]).1, pick(&HINV, p.ints[1]).1, pick(&UPLO, p.ints[2]).1);
    let [a, g, q, s] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let mut a1 = a.clone();
    let (mut ni, mut lda, mut ldg, mut ldq, mut lds, mut info) = (dim(n), ld(&a1), ld(g), ld(q), ld(s), 0);
    let mut iwork = vec![0i32; 2 * n.max(1)];
    let mut ldwork = dim((4 * n).max(2) + 64 * n);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::sb02mu_(&dico, &hinv, &uplo, &mut ni, a1.as_ptr_mut(), &mut lda, g.as_ptr_mut(), &mut ldg, q.as_ptr_mut(), &mut ldq,
            s.as_ptr_mut(), &mut lds, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info == 0 {
        *a = a1;
        if dico == b'D' {
            p.scalars[0] = dwork[1];
        }
    }
    Status::from_info(info)
}

/// LDG = 8 < N = 9: Rust "G", Fortran INFO = -8.
fn sb02mu_bad_g() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, SHORT), ones(BAD_N, BAD_N), Mat::zeros(18, 18)], scalars: vec![-1.0], ints: vec![0, 0, 0] }
}

// ---- SB02MD: Riccati equation by the Schur method.
// mats = [A, G, Q (-> X), S, U (2n x 2n), WR, WI (2n x 1)]; scalars = [rcond, scale, rconda]; ints = [dico, hinv, uplo, scal, sort] ----

const SCAL: [(sb02::Scal, u8); 2] = [(sb02::Scal::General, b'G'), (sb02::Scal::None, b'N')];
const SORT: [(sb02::Sort, u8); 2] = [(sb02::Sort::Stable, b'S'), (sb02::Sort::Unstable, b'U')];

fn sb02md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2, 2, 2, 2]);
    let mut mats = riccati_mats(n, rng, ints[2] == 0);
    mats.extend([Mat::zeros(2 * n, 2 * n), Mat::zeros(2 * n, 2 * n), Mat::zeros(2 * n, 1), Mat::zeros(2 * n, 1)]);
    Problem { mats, scalars: vec![0.0, 0.0, -1.0], ints }
}

fn sb02md_rust(p: &mut Problem) -> Status {
    let i = &p.ints;
    let (dico, hinv, uplo, scal, sort) =
        (pick(&DICO, i[0]).0, pick(&HINV, i[1]).0, pick(&UPLO, i[2]).0, pick(&SCAL, i[3]).0, pick(&SORT, i[4]).0);
    let [a, g, q, s, u, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let r = sb02::sb02md(dico, hinv, uplo, scal, sort, a.as_mut(), g.as_ref(), q.as_ref());
    if let Ok(o) = &r {
        q.copy_from(&o.x);
        s.copy_from(&o.s);
        u.copy_from(&o.u);
        wr.col_as_slice_mut(0).copy_from_slice(&o.wr);
        wi.col_as_slice_mut(0).copy_from_slice(&o.wi);
        p.scalars = vec![o.rcond, o.scale, o.rconda.unwrap_or(-1.0)];
    }
    Status::from_result(&r)
}

fn sb02md_fortran(p: &mut Problem) -> Status {
    let i = &p.ints;
    let (dico, hinv, uplo, scal, sort) =
        (pick(&DICO, i[0]).1, pick(&HINV, i[1]).1, pick(&UPLO, i[2]).1, pick(&SCAL, i[3]).1, pick(&SORT, i[4]).1);
    let [a, g, q, s, u, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (mut a1, mut q1) = (a.clone(), q.clone());
    let (mut ni, mut lda, mut ldg, mut ldq, mut lds, mut ldu) = (dim(n), ld(&a1), ld(g), ld(&q1), dim(2 * n).max(1), ld(u));
    // SB02MD scales S(N+1,1) and S(1,N+1) with DLASCL leading dimension N2 instead of LDS
    // (reference bug, harmless only when LDS = 2N), so S is passed contiguously with LDS = 2N.
    let mut sbuf = vec![0.0; 4 * n * n];
    let (mut rcond, mut info) = (0.0, 0);
    let mut iwork = vec![0i32; 2 * n.max(1)];
    let mut bwork = vec![0i32; 2 * n.max(1)];
    let mut ldwork = dim((6 * n).max(3) + 128 * n);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::sb02md_(&dico, &hinv, &uplo, &scal, &sort, &mut ni, a1.as_ptr_mut(), &mut lda, g.as_ptr_mut(), &mut ldg,
            q1.as_ptr_mut(), &mut ldq, &mut rcond, wr.as_ptr_mut(), wi.as_ptr_mut(), sbuf.as_mut_ptr(), &mut lds,
            u.as_ptr_mut(), &mut ldu, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut info,
            1, 1, 1, 1, 1);
    }
    if info == 0 {
        *a = a1;
        *q = q1;
        *s = Mat::from_fn(2 * n, 2 * n, |i, j| sbuf[i + j * 2 * n]);
        p.scalars = vec![rcond, dwork[1], if dico == b'D' { dwork[2] } else { -1.0 }];
    }
    Status::from_info(info)
}

/// The ordered Schur form is not unique: Schur vectors carry a sign freedom and the
/// standardised 2x2 blocks and the order inside the selected group depend on rounding in
/// the reordering swaps. S and U are therefore replaced by the invariant U S U' (the
/// possibly scaled Hamiltonian or symplectic matrix), which both sides must reproduce;
/// X, the eigenvalues and the condition numbers are compared directly.
fn sb02md_clean(p: &mut Problem) {
    let us: Mat<f64> = &p.mats[4] * &p.mats[3] * p.mats[4].transpose();
    p.mats[3] = us;
    p.mats[4] = Mat::zeros(0, 0);
    // RCOND is the condition of U11, which depends on the Schur basis chosen inside the
    // stable subspace (it changes with the order of the selected blocks), so it is not compared.
    p.scalars[0] = 0.0;
    // Eigenvalue order inside each half follows the reordering; sort each half by (re, im),
    // with re quantised so the two members of a conjugate pair (equal re up to rounding) keep im order.
    let n2 = p.mats[5].nrows();
    for half in [0..n2 / 2, n2 / 2..n2] {
        let mut ev: Vec<(f64, f64)> = half.clone().map(|k| (p.mats[5][(k, 0)], p.mats[6][(k, 0)])).collect();
        let q = |x: f64| (x * 1e6).round();
        ev.sort_by(|x, y| q(x.0).total_cmp(&q(y.0)).then(x.1.total_cmp(&y.1)));
        for (k, (re, im)) in half.zip(ev) {
            p.mats[5][(k, 0)] = re;
            p.mats[6][(k, 0)] = im;
        }
    }
}

/// LDG = 8 < N = 9: Rust "G", Fortran INFO = -10.
fn sb02md_bad_g() -> Problem {
    let mut mats = vec![ones(BAD_N, BAD_N), ones(SHORT, SHORT), ones(BAD_N, BAD_N)];
    mats.extend([Mat::zeros(18, 18), Mat::zeros(18, 18), Mat::zeros(18, 1), Mat::zeros(18, 1)]);
    Problem { mats, scalars: vec![0.0, 0.0, -1.0], ints: vec![0, 0, 0, 0, 0] }
}
