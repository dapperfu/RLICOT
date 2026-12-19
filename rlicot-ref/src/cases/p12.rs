//! Comparison cases for port group p12 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::la::dgees::dgees;
use rlicot::s::sb02::{sb02qd, sb02sd, Sb02qdFact, Sb02qdJob, Sb02qdLyapun, Sb02qdResult};

/// Purpose: The comparison cases of group p12.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "sb02qd", sizes: RIC_SIZES, make: sb02qd_make, rust: sb02qd_rust, fortran: sb02qd_fortran, illegal: &[ric_bad_x], clean: ric_clean, tol_k: 2000.0, ..Case::DEFAULT },
    Case { name: "sb02sd", sizes: RIC_SIZES, make: sb02sd_make, rust: sb02sd_rust, fortran: sb02sd_fortran, illegal: &[ric_bad_x], clean: ric_clean, tol_k: 2000.0, ..Case::DEFAULT },
];

const RIC_SIZES: &[usize] = &[4, 16, 48];
const JOB: [(Sb02qdJob, u8); 3] = [(Sb02qdJob::Rcond, b'C'), (Sb02qdJob::Ferr, b'E'), (Sb02qdJob::Both, b'B')];
const FACT: [(Sb02qdFact, u8); 2] = [(Sb02qdFact::NotFactored, b'N'), (Sb02qdFact::Factored, b'F')];
const TRANA: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];
const LYAP: [(Sb02qdLyapun, u8); 2] = [(Sb02qdLyapun::Original, b'O'), (Sb02qdLyapun::Reduced, b'R')];

fn sym(rng: &mut SmallRng, n: usize, shift: f64) -> Mat<f64> {
    let b = random_mat(rng, n, n);
    Mat::from_fn(n, n, |i, j| (0..n).map(|k| b[(i, k)] * b[(j, k)]).sum::<f64>() / n.max(1) as f64 + if i == j { shift } else { 0.0 })
}

/// Random problem. mats = [A, T, U, G, Q, X]; scalars = [sep, rcond, ferr];
/// ints = [job, fact, trana, uplo, lyapun] + [perturbed] after a call.
/// For the continuous case Q makes X the exact solution; for FACT = 'F' the
/// Schur factors of Ac are computed here so both sides read the same input.
fn ric_make(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let a = random_mat(rng, n, n);
    let g = sym(rng, n, 0.0);
    let x = sym(rng, n, 0.5);
    let ints = vec![rng.random_range(0..3), rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2)];
    let notrna = ints[2] == 0;
    let q = if discrete {
        sym(rng, n, 0.5)
    } else {
        // Q = X*G*X - op(A)'*X - X*op(A).
        let oa = if notrna { a.clone() } else { a.transpose().to_owned() };
        &x * &g * &x - oa.transpose() * &x - &x * &oa
    };
    let mut t = Mat::<f64>::zeros(n, n);
    let mut u = Mat::<f64>::zeros(n, n);
    if ints[1] == 1 {
        let ac = if discrete {
            let mut ig = Mat::<f64>::identity(n, n) + &g * &x;
            let mut y = if notrna { a.clone() } else { a.transpose().to_owned() };
            rlicot::la::dgesv::dgesv(ig.as_mut(), y.as_mut()).unwrap();
            if notrna { y } else { y.transpose().to_owned() }
        } else if notrna {
            &a - &g * &x
        } else {
            &a - &x * &g
        };
        t.copy_from(&ac);
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        dgees(t.as_mut(), u.as_mut(), &mut wr, &mut wi).unwrap();
    }
    Problem { mats: vec![a, t, u, g, q, x], scalars: vec![0.0; 3], ints }
}

fn sb02qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    ric_make(n, rng, false)
}

fn sb02sd_make(n: usize, rng: &mut SmallRng) -> Problem {
    ric_make(n, rng, true)
}

/// X with the wrong shape: both sides reject it (LDX < N on the Fortran side).
fn ric_bad_x() -> Problem {
    let mut p = ric_make(3, &mut crate::rng(7), false);
    p.ints[1] = 0;
    p.mats[5] = Mat::zeros(2, 3);
    p
}

type RicFn = fn(
    Sb02qdJob,
    Sb02qdFact,
    Trans,
    Uplo,
    Sb02qdLyapun,
    faer::MatRef<'_, f64>,
    faer::MatMut<'_, f64>,
    faer::MatMut<'_, f64>,
    faer::MatRef<'_, f64>,
    faer::MatRef<'_, f64>,
    faer::MatRef<'_, f64>,
) -> rlicot::error::Result<Sb02qdResult>;

fn ric_rust(p: &mut Problem, f: RicFn) -> Status {
    let i = p.ints.clone();
    let [a, t, u, g, q, x] = &mut p.mats[..] else { unreachable!() };
    let r = f(JOB[i[0] as usize].0, FACT[i[1] as usize].0, TRANA[i[2] as usize].0, UPLO[i[3] as usize].0, LYAP[i[4] as usize].0, a.as_ref(), t.as_mut(), u.as_mut(), g.as_ref(), q.as_ref(), x.as_ref());
    let st = Status::from_result(&r);
    if let Ok(r) = r {
        p.scalars = vec![r.sep.unwrap_or(0.0), r.rcond.unwrap_or(0.0), r.ferr.unwrap_or(0.0)];
        p.ints.push(r.perturbed as i32);
    }
    st
}

fn sb02qd_rust(p: &mut Problem) -> Status {
    ric_rust(p, sb02qd)
}

fn sb02sd_rust(p: &mut Problem) -> Status {
    ric_rust(p, sb02sd)
}

fn ric_fortran(p: &mut Problem, discrete: bool) -> Status {
    let i = p.ints.clone();
    let (job, fact, trana, uplo, lyap) = (JOB[i[0] as usize].1, FACT[i[1] as usize].1, TRANA[i[2] as usize].1, UPLO[i[3] as usize].1, LYAP[i[4] as usize].1);
    let n = p.mats[1].nrows();
    let mut nn = dim(n);
    let [a, t, u, g, q, x] = &mut p.mats[..] else { unreachable!() };
    let (mut lda, mut ldt, mut ldu, mut ldg, mut ldq, mut ldx) = (ld(a), ld(t), ld(u), ld(g), ld(q), ld(x));
    if x.nrows() < n {
        // Reproduce the Rust shape error as LDX < N.
        ldx = dim(x.nrows());
    }
    let mut ldwork = dim((6 * n * n + 6 * n + 3).max(1));
    let mut iwork = vec![0i32; (n * n).max(1)];
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut sep, mut rcond, mut ferr) = (0.0, 0.0, 0.0);
    let mut info = 0;
    let fun = if discrete { ffi::sb02sd_ } else { ffi::sb02qd_ };
    unsafe {
        fun(
            &job, &fact, &trana, &uplo, &lyap, &mut nn, a.as_ptr_mut(), &mut lda, t.as_ptr_mut(), &mut ldt, u.as_ptr_mut(), &mut ldu,
            g.as_ptr_mut(), &mut ldg, q.as_ptr_mut(), &mut ldq, x.as_ptr_mut(), &mut ldx, &mut sep, &mut rcond, &mut ferr,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1, 1,
        )
    };
    let st = Status::from_info(if info == dim(n) + 1 { 0 } else { info });
    if st == Status::Ok {
        p.scalars = vec![sep, rcond, ferr];
        p.ints.push((info == dim(n) + 1) as i32);
    }
    st
}

fn sb02qd_fortran(p: &mut Problem) -> Status {
    ric_fortran(p, false)
}

fn sb02sd_fortran(p: &mut Problem) -> Status {
    ric_fortran(p, true)
}

/// Purpose: Mask the Schur factors T and U, and SEP/RCOND/FERR, when FACT = 'N'.
/// Rationale: The port's DGEES may return a different (equally valid) real Schur form than LAPACK's
/// (Schur vector signs, 2x2 block normalization; O(1) differences in T seen for n >= 3), and the
/// DLACON estimates depend on that basis, as for SB03MD in p04. With FACT = 'F' both sides read the
/// same T and U, and all estimates are compared.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn ric_clean(p: &mut Problem) {
    if p.ints[1] == 0 {
        p.mats[1].fill(0.0);
        p.mats[2].fill(0.0);
        p.scalars = vec![0.0; 3];
    }
}
