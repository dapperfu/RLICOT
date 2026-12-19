//! Comparison cases for port group p13 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::la::dgees::dgees;
use rlicot::s::sb03::{self, Sb03qdFact, Sb03qdJob, Sb03qdLyapun};

const SB03_SIZES: &[usize] = &[8, 32, 64];

pub const CASES: &[Case] = &[
    Case { name: "sb03ou", sizes: SB03_SIZES, tol_k: 2000.0, make: ou_make, rust: ou_rust, fortran: ou_fortran, clean: ou_clean, ..Case::DEFAULT },
    Case { name: "sb03qd", sizes: SB03_SIZES, tol_k: 200.0, make: qd_make, illegal: &[qd_bad_scale], rust: qd_rust, fortran: qd_fortran, clean: qd_clean, ..Case::DEFAULT },
    Case { name: "sb03sd", sizes: SB03_SIZES, tol_k: 200.0, make: sd_make, illegal: &[sd_bad_scale], rust: sd_rust, fortran: sd_fortran, clean: qd_clean, ..Case::DEFAULT },
];

/// Random real Schur matrix with stable (`discr = false`) or convergent spectrum,
/// mixing 1-by-1 and standardized 2-by-2 blocks.
fn schur_stable(n: usize, rng: &mut SmallRng, discr: bool) -> Mat<f64> {
    let mut s = Mat::<f64>::zeros(n, n);
    let off = 0.3 / (n.max(1) as f64).sqrt();
    for j in 0..n {
        for i in 0..j {
            s[(i, j)] = off * rng.random_range(-1.0..1.0);
        }
    }
    let mut i = 0;
    while i < n {
        let (re, im): (f64, f64) = if discr {
            (rng.random_range(-0.6..0.6), rng.random_range(0.1..0.5))
        } else {
            (rng.random_range(-2.0..-0.5), rng.random_range(0.2..1.5))
        };
        if i + 1 < n && rng.random_range(0..2) == 1 {
            let b = im * rng.random_range(0.5..2.0);
            s[(i, i)] = re;
            s[(i + 1, i + 1)] = re;
            s[(i, i + 1)] = b;
            s[(i + 1, i)] = -im * im / b;
            i += 2;
        } else {
            s[(i, i)] = re;
            i += 1;
        }
    }
    s
}

// ---- SB03OU. mats = [A, B, U, tau]; scalars = [scale]; ints = [discr, ltrans, perturbed] ----
fn ou_make(n: usize, rng: &mut SmallRng) -> Problem {
    let discr = rng.random_range(0..2);
    let ltrans = rng.random_range(0..2);
    let a = schur_stable(n, rng, discr == 1);
    let m = rng.random_range(0..n + 3);
    let b = if ltrans == 1 { random_mat(rng, n, m) } else { random_mat(rng, m, n) };
    let tau = Mat::<f64>::zeros(n.min(m).max(1), 1);
    Problem { mats: vec![a, b, Mat::zeros(n, n), tau], scalars: vec![0.0], ints: vec![discr, ltrans, 0] }
}
fn ou_rust(p: &mut Problem) -> Status {
    let (discr, lt) = (p.ints[0] == 1, p.ints[1] == 1);
    let [a, b, u, tau] = &mut p.mats[..] else { unreachable!() };
    let res = sb03::sb03ou(discr, lt, a.as_ref(), b.as_mut(), u.as_mut());
    if let Ok(r) = &res {
        p.scalars[0] = r.scale;
        p.ints[2] = r.perturbed as i32;
        for (i, t) in r.tau.iter().enumerate() {
            tau[(i, 0)] = *t;
        }
    }
    Status::from_result(&res)
}
fn ou_fortran(p: &mut Problem) -> Status {
    let (mut discr, mut lt) = (p.ints[0], p.ints[1]);
    let [a, b, u, tau] = &mut p.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let m = if lt == 1 { b.ncols() } else { b.nrows() };
    let (mut n, mut mm, mut lda, mut ldb, mut ldu) = (dim(nn), dim(m), ld(a), ld(b), ld(u));
    let mut scale = 0.0;
    let mut ldwork = dim((4 * nn).max(64 * (nn + m)).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    unsafe {
        ffi::sb03ou_(&mut discr, &mut lt, &mut n, &mut mm, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, tau.as_ptr_mut(), u.as_ptr_mut(), &mut ldu, &mut scale, dwork.as_mut_ptr(), &mut ldwork, &mut info)
    };
    if info == 1 {
        p.ints[2] = 1;
        info = 0;
    }
    if info == 0 {
        p.scalars[0] = scale;
    }
    Status::from_info(info)
}
/// Purpose: Compare only the upper triangle of the factor U.
/// Rationale: The strict lower part of U is not referenced by SB03OT and holds leftovers.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn ou_clean(p: &mut Problem) {
    keep_triangle(&mut p.mats[2], true);
}

// ---- SB03QD / SB03SD. mats = [A, T, U, C, X]; scalars = [scale, sep, rcond, ferr];
// ints = [job, fact, trana, uplo, lyapun, info] ----
const JOBS: [(Sb03qdJob, u8); 3] = [(Sb03qdJob::Rcond, b'C'), (Sb03qdJob::Ferr, b'E'), (Sb03qdJob::Both, b'B')];
const FACTS: [(Sb03qdFact, u8); 2] = [(Sb03qdFact::Factored, b'F'), (Sb03qdFact::NotFactored, b'N')];
const TRANS: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];
const UPLOS: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')];
const LYAPS: [(Sb03qdLyapun, u8); 2] = [(Sb03qdLyapun::Original, b'O'), (Sb03qdLyapun::Reduced, b'R')];

fn sym(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let mut x = random_mat(rng, n, n);
    for j in 0..n {
        for i in 0..j {
            x[(j, i)] = x[(i, j)];
        }
    }
    x
}

fn qd_problem(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let mut ints = vec![rng.random_range(0..3), rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2), 0];
    /* Purpose: Use FACT = 'N' only below the DHSEQR multishift crossover (N < 15).
     * Rationale: Above it the Fortran and Rust Schur forms order the eigenvalues
     * differently, and the DLACON estimates (SEP, RCOND, FERR) depend on that basis.
     * Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md */
    if n >= 15 {
        ints[1] = 0;
    }
    let r = (n as f64).sqrt() + 1.0;
    let mut a = random_mat(rng, n, n);
    for j in 0..n {
        for i in 0..n {
            if discrete {
                a[(i, j)] /= r;
            } else if i == j {
                a[(i, j)] -= r;
            }
        }
    }
    // Occasionally exercise the A = I and A = 0 shortcuts.
    match rng.random_range(0..10) {
        0 => a = Mat::identity(n, n),
        1 => a = Mat::zeros(n, n),
        _ => {}
    }
    let (mut t, mut u) = (Mat::<f64>::zeros(n, n), Mat::<f64>::zeros(n, n));
    if ints[1] == 0 {
        t.copy_from(&a);
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        dgees(t.as_mut(), u.as_mut(), &mut wr, &mut wi).expect("dgees");
    }
    let c = sym(rng, n);
    let x = sym(rng, n);
    let scale = rng.random_range(0.5..1.0);
    Problem { mats: vec![a, t, u, c, x], scalars: vec![scale, 0.0, 0.0, 0.0], ints }
}

fn qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    qd_problem(n, rng, false)
}
fn sd_make(n: usize, rng: &mut SmallRng) -> Problem {
    qd_problem(n, rng, true)
}

fn qd_rust_common(p: &mut Problem, discrete: bool) -> Status {
    let i = &p.ints;
    let (job, fact, trana, uplo, ly) = (pick(&JOBS, i[0]).0, pick(&FACTS, i[1]).0, pick(&TRANS, i[2]).0, pick(&UPLOS, i[3]).0, pick(&LYAPS, i[4]).0);
    let [a, t, u, c, x] = &mut p.mats[..] else { unreachable!() };
    let res = if discrete {
        sb03::sb03sd(job, fact, trana, uplo, ly, p.scalars[0], a.as_ref(), t.as_mut(), u.as_mut(), c.as_ref(), x.as_mut())
    } else {
        sb03::sb03qd(job, fact, trana, uplo, ly, p.scalars[0], a.as_ref(), t.as_mut(), u.as_mut(), c.as_ref(), x.as_ref())
    };
    if let Ok(r) = &res {
        p.scalars[1] = r.sep.unwrap_or(0.0);
        p.scalars[2] = r.rcond.unwrap_or(0.0);
        p.scalars[3] = r.ferr.unwrap_or(0.0);
        p.ints[5] = if r.perturbed { dim(t.nrows()) + 1 } else { 0 };
    }
    Status::from_result(&res)
}
fn qd_rust(p: &mut Problem) -> Status {
    qd_rust_common(p, false)
}
fn sd_rust(p: &mut Problem) -> Status {
    qd_rust_common(p, true)
}

fn qd_fortran_common(p: &mut Problem, discrete: bool) -> Status {
    let i = &p.ints;
    let (jb, fc, tr, ul, ly) = (pick(&JOBS, i[0]).1, pick(&FACTS, i[1]).1, pick(&TRANS, i[2]).1, pick(&UPLOS, i[3]).1, pick(&LYAPS, i[4]).1);
    let [a, t, u, c, x] = &mut p.mats[..] else { unreachable!() };
    let n = t.nrows();
    let (mut nn, mut lda, mut ldt, mut ldu, mut ldc, mut ldx) = (dim(n), ld(a), ld(t), ld(u), ld(c), ld(x));
    let mut scale = p.scalars[0];
    let (mut sep, mut rcond, mut ferr) = (0.0, 0.0, 0.0);
    let mut iwork = vec![0i32; (n * n).max(1)];
    let mut ldwork = dim(4 * n * n + 10 * n + 10);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    unsafe {
        let f = if discrete { ffi::sb03sd_ } else { ffi::sb03qd_ };
        f(&jb, &fc, &tr, &ul, &ly, &mut nn, &mut scale, a.as_ptr_mut(), &mut lda, t.as_ptr_mut(), &mut ldt, u.as_ptr_mut(), &mut ldu, c.as_ptr_mut(), &mut ldc, x.as_ptr_mut(), &mut ldx, &mut sep, &mut rcond, &mut ferr, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1, 1);
    }
    if info >= 0 && info != dim(n) + 1 && info != 0 {
        return Status::from_info(info);
    }
    if info >= 0 {
        // Fortran leaves outputs that were not requested untouched (0 here), as the Rust None does.
        p.scalars[1] = sep;
        p.scalars[2] = rcond;
        p.scalars[3] = ferr;
        p.ints[5] = info;
        return Status::Ok;
    }
    Status::from_info(info)
}
fn qd_fortran(p: &mut Problem) -> Status {
    qd_fortran_common(p, false)
}
fn sd_fortran(p: &mut Problem) -> Status {
    qd_fortran_common(p, true)
}

/// Purpose: Skip the Schur factors computed for FACT = 'N'.
/// Rationale: The real Schur form is not unique (eigenvalue order, signs); the
/// Rust and Fortran DGEES occasionally return different valid forms. The
/// estimates (scalars) are still compared.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn qd_clean(p: &mut Problem) {
    if p.ints[1] == 1 {
        p.mats[1].fill(0.0);
        p.mats[2].fill(0.0);
    }
}

/// SCALE > 1: Rust "SCALE", Fortran INFO = -7.
fn qd_bad_scale() -> Problem {
    let mut p = qd_problem(3, &mut crate::rng(5), false);
    p.scalars[0] = 2.0;
    p
}
fn sd_bad_scale() -> Problem {
    let mut p = qd_problem(3, &mut crate::rng(5), true);
    p.scalars[0] = 2.0;
    p
}
