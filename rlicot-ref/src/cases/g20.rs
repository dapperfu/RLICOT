//! Comparison cases for group g20: sb04px sb04py sb04qr sb04qu sb04qy sb04rv sb04rw sb04rx sb04ry.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb04;

/// Purpose: Registry entries for the SB04P*, SB04Q* and SB04R* building blocks.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "sb04px", sizes: SCALAR_SIZES, make: sb04px_make, rust: sb04px_rust, fortran: sb04px_fortran, clean: sb04px_clean, ..Case::DEFAULT },
    Case { name: "sb04py", sizes: SB04_SIZES, tol_k: 64.0, make: sb04py_make, illegal: &[sb04py_bad_isgn], rust: sb04py_rust_any, fortran: sb04py_fortran, clean: sb04py_clean, ..Case::DEFAULT },
];

/// O(n^3) solvers: keep the largest benchmark well under a second.
const SB04_SIZES: &[usize] = &[8, 64, 256];

const ISGN: [i32; 2] = [1, -1];

/// Status for a routine whose Fortran INFO = 1 is a "perturbed" warning the port returns as a flag.
fn warn_status(perturbed: bool) -> Status {
    if perturbed { Status::Computation(1) } else { Status::Ok }
}

/// Random matrix scaled by `s`.
#[allow(dead_code)]
fn scaled(rng: &mut SmallRng, m: usize, n: usize, s: f64) -> Mat<f64> {
    let mut a = random_mat(rng, m, n);
    for j in 0..n {
        for i in 0..m {
            a[(i, j)] *= s;
        }
    }
    a
}

// ---- SB04PX: 1x1/2x2 op(TL) X op(TR) + isgn X = scale B. mats = [TL, TR, B, X]; ints = [tranl, tranr, isgn]; scalars = [scale, xnorm] ----

fn sb04px_make(_: usize, rng: &mut SmallRng) -> Problem {
    let (n1, n2) = (rng.random_range(1..=2), rng.random_range(1..=2));
    let mats = vec![random_mat(rng, n1, n1), random_mat(rng, n2, n2), random_mat(rng, n1, n2), Mat::zeros(n1, n2)];
    Problem { mats, scalars: vec![0.0, 0.0], ints: modes(rng, &[2, 2, 2]) }
}

fn sb04px_rust(p: &mut Problem) -> Status {
    let (tl, tr, isgn) = (p.ints[0] == 1, p.ints[1] == 1, ISGN[p.ints[2] as usize]);
    let [l, r, b, x] = mats_of(p) else { unreachable!() };
    let res = sb04::sb04px(tl, tr, isgn, l.as_ref(), r.as_ref(), b.as_ref(), x.as_mut());
    let st = Status::from_result(&res);
    if let Ok(o) = res {
        p.scalars = vec![o.scale, o.xnorm];
        return warn_status(o.perturbed);
    }
    st
}

fn sb04px_fortran(p: &mut Problem) -> Status {
    let (mut tl, mut tr, mut isgn) = (p.ints[0], p.ints[1], ISGN[p.ints[2] as usize]);
    let [l, r, b, x] = mats_of(p) else { unreachable!() };
    let (mut n1, mut n2) = (dim(l.nrows()), dim(r.nrows()));
    let (mut ldl, mut ldr, mut ldb, mut ldx) = (ld(l), ld(r), ld(b), ld(x));
    let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
    unsafe {
        ffi::sb04px_(&mut tl, &mut tr, &mut isgn, &mut n1, &mut n2, l.as_ptr_mut(), &mut ldl, r.as_ptr_mut(), &mut ldr,
            b.as_ptr_mut(), &mut ldb, &mut scale, x.as_ptr_mut(), &mut ldx, &mut xnorm, &mut info);
    }
    p.scalars = vec![scale, xnorm];
    Status::from_info(info)
}

/// Only X, SCALE and XNORM are outputs.
fn sb04px_clean(p: &mut Problem) {
    p.mats.drain(0..3);
}

// ---- SB04PY: op(A) X op(B) + isgn X = scale C, A and B in Schur canonical form. mats = [A, B, C]; ints = [trana, tranb, isgn]; scalars = [scale] ----

/// Purpose: An n x n upper quasi-triangular matrix in Schur canonical form with spectral radius below 0.9.
/// Rationale: SB04PY assumes standardised 2x2 blocks (equal diagonal, off-diagonals of opposite sign); keeping
/// all eigenvalues inside |z| < 0.9 keeps A and -isgn*B away from reciprocal eigenvalues, so the solution is well conditioned.
fn schur_form(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let mut a = scaled(rng, n, n, 0.5 / (n as f64).sqrt());
    keep_triangle(&mut a, true);
    let mut j = 0;
    while j < n {
        if j + 1 < n && rng.random_bool(0.4) {
            let (re, p, q) = (rng.random_range(-0.6..0.6), rng.random_range(0.05..0.5), rng.random_range(0.05..0.5));
            let s = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
            a[(j, j)] = re;
            a[(j + 1, j + 1)] = re;
            a[(j, j + 1)] = s * p;
            a[(j + 1, j)] = -s * q;
            j += 2;
        } else {
            a[(j, j)] = rng.random_range(-0.85..0.85);
            j += 1;
        }
    }
    a
}

fn sb04py_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n + rng.random_range(0..3);
    let mats = vec![schur_form(rng, m), schur_form(rng, n), random_mat(rng, m, n)];
    Problem { mats, scalars: vec![0.0], ints: modes(rng, &[2, 2, 2]) }
}

fn sb04py_rust(p: &mut Problem) -> Status {
    let (ta, tb, isgn) = (pick(&TRANS, p.ints[0]).0, pick(&TRANS, p.ints[1]).0, ISGN[p.ints[2] as usize]);
    let [a, b, c] = mats_of(p) else { unreachable!() };
    let res = sb04::sb04py(ta, tb, isgn, a.as_ref(), b.as_ref(), c.as_mut());
    let st = Status::from_result(&res);
    if let Ok(o) = res {
        p.scalars = vec![o.scale];
        return warn_status(o.perturbed);
    }
    st
}

fn sb04py_fortran(p: &mut Problem) -> Status {
    let (ta, tb, mut isgn) = (pick(&TRANS, p.ints[0]).1, pick(&TRANS, p.ints[1]).1, ISGN[p.ints[2] as usize]);
    if p.ints.len() > 3 {
        isgn = p.ints[3];
    }
    let [a, b, c] = mats_of(p) else { unreachable!() };
    let (mut m, mut n) = (dim(a.nrows()), dim(b.nrows()));
    let (mut lda, mut ldb, mut ldc, mut scale, mut info) = (ld(a), ld(b), ld(c), 0.0, 0);
    let mut dwork = vec![0.0; 2 * a.nrows().max(1)];
    unsafe {
        ffi::sb04py_(&ta, &tb, &mut isgn, &mut m, &mut n, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, &mut scale, dwork.as_mut_ptr(), &mut info, 1, 1);
    }
    p.scalars = vec![scale];
    Status::from_info(info)
}

/// Rust side of the illegal ISGN case: ints[3] overrides the ISGN table.
fn sb04py_rust_any(p: &mut Problem) -> Status {
    if p.ints.len() > 3 {
        let [a, b, c] = mats_of(p) else { unreachable!() };
        return Status::from_result(&sb04::sb04py(Trans::No, Trans::No, 0, a.as_ref(), b.as_ref(), c.as_mut()));
    }
    sb04py_rust(p)
}

fn sb04py_bad_isgn() -> Problem {
    Problem { mats: vec![Mat::identity(2, 2), Mat::identity(2, 2), Mat::zeros(2, 2)], scalars: vec![0.0], ints: vec![0, 0, 0, 0] }
}

/// Only C (the solution X) and SCALE are outputs.
fn sb04py_clean(p: &mut Problem) {
    p.mats.drain(0..2);
}
