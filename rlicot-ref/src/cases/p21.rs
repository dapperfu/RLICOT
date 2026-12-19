//! Comparison cases for port group p21 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::la::dgees::dgees;
use rlicot::s::sb03::{self, Sb03mdFact, Sb03qdFact, Sb03qdLyapun, Sb03tdJob};

const SIZES: &[usize] = &[8, 32, 64];
const DICOS: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const OD_FACTS: [(Sb03mdFact, u8); 2] = [(Sb03mdFact::Factored, b'F'), (Sb03mdFact::NotFactored, b'N')];
const TRANS: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];
const UPLOS: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')];
const JOBS: [(Sb03tdJob, u8); 5] = [
    (Sb03tdJob::Solution, b'X'),
    (Sb03tdJob::Separation, b'S'),
    (Sb03tdJob::Rcond, b'C'),
    (Sb03tdJob::Ferr, b'E'),
    (Sb03tdJob::All, b'A'),
];
const FACTS: [(Sb03qdFact, u8); 2] = [(Sb03qdFact::Factored, b'F'), (Sb03qdFact::NotFactored, b'N')];
const LYAPS: [(Sb03qdLyapun, u8); 2] = [(Sb03qdLyapun::Original, b'O'), (Sb03qdLyapun::Reduced, b'R')];

/// Purpose: Registry entries for SB03OD, SB03TD and SB03UD.
/// Rationale: Inputs are stable (or convergent) and well separated so the results agree
/// to rounding. FACT = 'N' is used only for N < 15: above the DHSEQR multishift
/// crossover the Fortran and Rust Schur forms differ, and the Schur factors are masked.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "sb03od", sizes: SIZES, tol_k: 2000.0, make: od_make, illegal: &[od_bad_q], rust: od_rust, fortran: od_fortran, clean: od_clean, ..Case::DEFAULT },
    Case { name: "sb03td", sizes: SIZES, tol_k: 2000.0, make: td_make, illegal: &[td_bad_scale], rust: td_rust, fortran: td_fortran, clean: td_clean, ..Case::DEFAULT },
    Case { name: "sb03ud", sizes: SIZES, tol_k: 2000.0, make: ud_make, illegal: &[ud_bad_scale], rust: ud_rust, fortran: ud_fortran, clean: td_clean, ..Case::DEFAULT },
];

/// Random stable (continuous) or convergent (discrete) matrix.
fn stable(n: usize, rng: &mut SmallRng, discrete: bool) -> Mat<f64> {
    let r = (n as f64).sqrt() + 1.0;
    let mut a = random_mat(rng, n, n);
    for j in 0..n {
        for i in 0..n {
            if discrete {
                a[(i, j)] /= 1.5 * r;
            } else {
                a[(i, j)] /= r;
                if i == j {
                    a[(i, j)] -= 2.0;
                }
            }
        }
    }
    a
}

fn schur(a: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let n = a.nrows();
    let (mut t, mut u) = (a.clone(), Mat::<f64>::zeros(n, n));
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    dgees(t.as_mut(), u.as_mut(), &mut wr, &mut wi).expect("dgees");
    (t, u)
}

// ---- SB03OD. mats = [A, Q, B, U]; scalars = [scale]; ints = [dico, fact, trans, perturbed] ----
fn od_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = vec![rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2), 0];
    if n >= 15 {
        ints[1] = 0;
    }
    let a = stable(n, rng, ints[0] == 1);
    let (a, q) = if ints[1] == 0 { schur(&a) } else { (a, Mat::zeros(n, n)) };
    let m = rng.random_range(0..n + 3);
    let b = if ints[2] == 1 { random_mat(rng, n, m) } else { random_mat(rng, m, n) };
    Problem { mats: vec![a, q, b, Mat::zeros(n, n)], scalars: vec![0.0], ints }
}
fn od_rust(p: &mut Problem) -> Status {
    let (dico, fact, tr) = (pick(&DICOS, p.ints[0]).0, pick(&OD_FACTS, p.ints[1]).0, pick(&TRANS, p.ints[2]).0);
    let [a, q, b, u] = &mut p.mats[..] else { unreachable!() };
    let res = sb03::sb03od(dico, fact, tr, a.as_mut(), q.as_mut(), b.as_ref());
    if let Ok(r) = &res {
        *u = r.u.clone();
        p.scalars[0] = r.scale;
        p.ints[3] = r.perturbed as i32;
    }
    Status::from_result(&res)
}
fn od_fortran(p: &mut Problem) -> Status {
    let (dc, fc, tr) = (pick(&DICOS, p.ints[0]).1, pick(&OD_FACTS, p.ints[1]).1, pick(&TRANS, p.ints[2]).1);
    let [a, q, b, u] = &mut p.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let lt = p.ints[2] == 1;
    let m = if lt { b.ncols() } else { b.nrows() };
    let k = nn.max(m).max(1);
    let mut bw = Mat::<f64>::zeros(k, k);
    bw.as_mut().submatrix_mut(0, 0, b.nrows(), b.ncols()).copy_from(&*b);
    let (mut n, mut mm, mut lda, mut ldq, mut ldb) = (dim(nn), dim(m), ld(a), if q.nrows() < nn { dim(q.nrows().max(1)) } else { ld(q) }, ld(&bw));
    let mut scale = 0.0;
    let (mut wr, mut wi) = (vec![0.0; nn.max(1)], vec![0.0; nn.max(1)]);
    let mut ldwork = dim(8 * k * k + 16 * k + 16);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    unsafe {
        ffi::sb03od_(&dc, &fc, &tr, &mut n, &mut mm, a.as_ptr_mut(), &mut lda, q.as_ptr_mut(), &mut ldq, bw.as_ptr_mut(), &mut ldb, &mut scale, wr.as_mut_ptr(), wi.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info == 1 {
        p.ints[3] = 1;
        info = 0;
    }
    if info == 0 {
        p.scalars[0] = scale;
        if nn.min(m) > 0 || m == 0 {
            u.copy_from(bw.as_ref().submatrix(0, 0, nn, nn));
        }
    }
    Status::from_info(info)
}
/// Purpose: Skip the Schur factors computed for FACT = 'N'.
/// Rationale: The real Schur form is not unique; U itself is unique (nonnegative diagonal).
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn od_clean(p: &mut Problem) {
    if p.ints[1] == 1 {
        p.mats[0].fill(0.0);
        p.mats[1].fill(0.0);
    }
}
/// Q with N-1 rows: Rust "Q", Fortran INFO = -9 (LDQ < N).
fn od_bad_q() -> Problem {
    let mut p = od_make(3, &mut crate::rng(7));
    p.mats[1] = Mat::zeros(2, 3);
    p
}

// ---- SB03TD / SB03UD. mats = [A, T, U, C, X]; scalars = [scale, sep, rcond, ferr];
// ints = [job, fact, trana, uplo, lyapun, info] ----
fn sym(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let mut x = random_mat(rng, n, n);
    for j in 0..n {
        for i in 0..j {
            x[(j, i)] = x[(i, j)];
        }
    }
    x
}
fn td_problem(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let mut ints = vec![rng.random_range(0..5), rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2), 0];
    if n >= 15 {
        ints[1] = 0;
    }
    let a = stable(n, rng, discrete);
    let (t, u) = if ints[1] == 0 { schur(&a) } else { (Mat::zeros(n, n), Mat::zeros(n, n)) };
    let (c, x) = (sym(rng, n), sym(rng, n));
    let scale = rng.random_range(0.5..1.0);
    Problem { mats: vec![a, t, u, c, x], scalars: vec![scale, 0.0, 0.0, 0.0], ints }
}
fn td_make(n: usize, rng: &mut SmallRng) -> Problem {
    td_problem(n, rng, false)
}
fn ud_make(n: usize, rng: &mut SmallRng) -> Problem {
    td_problem(n, rng, true)
}
fn td_rust_common(p: &mut Problem, discrete: bool) -> Status {
    let i = &p.ints;
    let (job, fact, tr, ul, ly) = (pick(&JOBS, i[0]).0, pick(&FACTS, i[1]).0, pick(&TRANS, i[2]).0, pick(&UPLOS, i[3]).0, pick(&LYAPS, i[4]).0);
    let [a, t, u, c, x] = &mut p.mats[..] else { unreachable!() };
    let f = if discrete { sb03::sb03ud } else { sb03::sb03td };
    let res = f(job, fact, tr, ul, ly, p.scalars[0], a.as_ref(), t.as_mut(), u.as_mut(), c.as_ref(), x.as_mut());
    if let Ok(r) = &res {
        p.scalars[0] = r.scale;
        p.scalars[1] = r.sep.unwrap_or(0.0);
        p.scalars[2] = r.rcond.unwrap_or(0.0);
        p.scalars[3] = r.ferr.unwrap_or(0.0);
        p.ints[5] = if r.perturbed { dim(t.nrows()) + 1 } else { 0 };
    }
    Status::from_result(&res)
}
fn td_rust(p: &mut Problem) -> Status {
    td_rust_common(p, false)
}
fn ud_rust(p: &mut Problem) -> Status {
    td_rust_common(p, true)
}
fn td_fortran_common(p: &mut Problem, discrete: bool) -> Status {
    let i = &p.ints;
    let (jb, fc, tr, ul, ly) = (pick(&JOBS, i[0]).1, pick(&FACTS, i[1]).1, pick(&TRANS, i[2]).1, pick(&UPLOS, i[3]).1, pick(&LYAPS, i[4]).1);
    let [a, t, u, c, x] = &mut p.mats[..] else { unreachable!() };
    let n = t.nrows();
    let (mut nn, mut lda, mut ldt, mut ldu, mut ldc, mut ldx) = (dim(n), ld(a), ld(t), ld(u), ld(c), ld(x));
    let mut scale = p.scalars[0];
    let (mut sep, mut rcond, mut ferr) = (0.0, 0.0, 0.0);
    let (mut wr, mut wi) = (vec![0.0; n.max(1)], vec![0.0; n.max(1)]);
    let mut iwork = vec![0i32; (n * n).max(1)];
    let mut ldwork = dim(4 * n * n + 10 * n + 10);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    unsafe {
        let f = if discrete { ffi::sb03ud_ } else { ffi::sb03td_ };
        f(&jb, &fc, &tr, &ul, &ly, &mut nn, &mut scale, a.as_ptr_mut(), &mut lda, t.as_ptr_mut(), &mut ldt, u.as_ptr_mut(), &mut ldu, c.as_ptr_mut(), &mut ldc, x.as_ptr_mut(), &mut ldx, &mut sep, &mut rcond, &mut ferr, wr.as_mut_ptr(), wi.as_mut_ptr(), iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1, 1);
    }
    if info == 0 || info == dim(n) + 1 {
        // Outputs that were not requested stay 0, as the Rust None does.
        p.scalars[0] = scale;
        p.scalars[1] = sep;
        p.scalars[2] = rcond;
        p.scalars[3] = ferr;
        p.ints[5] = info;
        return Status::Ok;
    }
    Status::from_info(info)
}
fn td_fortran(p: &mut Problem) -> Status {
    td_fortran_common(p, false)
}
fn ud_fortran(p: &mut Problem) -> Status {
    td_fortran_common(p, true)
}
/// Purpose: Skip the Schur factors computed for FACT = 'N', and SEP for JOB = 'E'.
/// Rationale: The real Schur form is not unique. For JOB = 'E' the Fortran SB03QD/SB03SD
/// leaves SEP unset (it holds whatever the caller passed), so it is not an output.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn td_clean(p: &mut Problem) {
    if p.ints[1] == 1 {
        p.mats[1].fill(0.0);
        p.mats[2].fill(0.0);
    }
    if p.ints[0] == 3 {
        p.scalars[1] = 0.0;
    }
}
/// SCALE > 1 with JOB = 'C': Rust "SCALE", Fortran INFO = -7.
fn td_bad_scale() -> Problem {
    let mut p = td_problem(3, &mut crate::rng(5), false);
    p.ints[0] = 2;
    p.scalars[0] = 2.0;
    p
}
fn ud_bad_scale() -> Problem {
    let mut p = td_problem(3, &mut crate::rng(5), true);
    p.ints[0] = 2;
    p.scalars[0] = 2.0;
    p
}
