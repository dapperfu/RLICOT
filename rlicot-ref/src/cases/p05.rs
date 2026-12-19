//! Comparison cases for port group p05 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::la::dgees::dgees;
use rlicot::s::sb03;

pub const CASES: &[Case] = &[
    Case { name: "sb03qx", make: qx_make, rust: qx_rust, fortran: qx_fortran, illegal: &[qx_bad_norm as fn() -> Problem], tol_k: 100.0, ..Case::DEFAULT },
    Case { name: "sb03sx", make: sx_make, rust: sx_rust, fortran: sx_fortran, illegal: &[qx_bad_norm as fn() -> Problem], tol_k: 100.0, ..Case::DEFAULT },
    Case { name: "sb03qy", make: qy_make, rust: qy_rust, fortran: qy_fortran, tol_k: 100.0, ..Case::DEFAULT },
    Case { name: "sb03sy", make: sy_make, rust: sy_rust, fortran: sy_fortran, tol_k: 100.0, ..Case::DEFAULT },
    Case { name: "sb03rd", make: rd_make, rust: rd_rust, fortran: rd_fortran, clean: rd_clean, tol_k: 100.0, ..Case::DEFAULT },
];

const TRANS: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];
const UPLO2: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')];
const LYAP: [u8; 2] = [b'O', b'R'];
const QYJOB: [(sb03::Sb03qyJob, u8); 3] =
    [(sb03::Sb03qyJob::Sep, b'S'), (sb03::Sb03qyJob::Thnorm, b'T'), (sb03::Sb03qyJob::Both, b'B')];

/// Random A with eigenvalues kept away from Lyapunov singularity: shifted
/// left (continuous) or scaled inside the unit disc (discrete).
fn stable(n: usize, rng: &mut SmallRng, discrete: bool) -> Mat<f64> {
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
    a
}

/// Schur factors (T, U) of a stable random matrix, via the Rust DGEES.
fn schur(n: usize, rng: &mut SmallRng, discrete: bool) -> (Mat<f64>, Mat<f64>) {
    let mut t = stable(n, rng, discrete);
    let mut u = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    dgees(t.as_mut(), u.as_mut(), &mut wr, &mut wi).expect("dgees");
    (t, u)
}

fn sym(rng: &mut SmallRng, n: usize, positive: bool) -> Mat<f64> {
    let mut x = random_mat(rng, n, n);
    for j in 0..n {
        for i in 0..=j {
            let v = if positive { x[(i, j)].abs() } else { x[(i, j)] };
            x[(i, j)] = v;
            x[(j, i)] = v;
        }
    }
    x
}

// Shape-mismatch inputs are not used as illegal cases: faer pads the column
// stride, so the Fortran side sees a valid leading dimension and accepts them.

// ---- SB03QX / SB03SX: mats = [T, U, R], scalars = [xanorm, ferr], ints = [trana, uplo, lyapun, info] ----

fn qx_problem(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let (t, u) = schur(n, rng, discrete);
    let r = sym(rng, n, true);
    let ints = vec![rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2), 0];
    let xanorm = if rng.random_range(0..8) == 0 { 0.0 } else { rng.random_range(0.5..4.0) };
    Problem { mats: vec![t, u, r], scalars: vec![xanorm, 0.0], ints }
}

fn qx_make(n: usize, rng: &mut SmallRng) -> Problem {
    qx_problem(n, rng, false)
}

fn sx_make(n: usize, rng: &mut SmallRng) -> Problem {
    qx_problem(n, rng, true)
}

fn qx_rust_common(p: &mut Problem, discrete: bool) -> Status {
    let (trana, _) = pick(&TRANS, p.ints[0]);
    let (uplo, _) = pick(&UPLO2, p.ints[1]);
    let [t, u, r] = &mut p.mats[..] else { unreachable!() };
    let uo = if p.ints[2] == 0 { Some(u.as_ref()) } else { None };
    let f = if discrete { sb03::sb03sx } else { sb03::sb03qx };
    let res = f(trana, uplo, p.scalars[0], t.as_ref(), uo, r.as_mut());
    if let Ok(v) = &res {
        p.scalars[1] = v.ferr;
        p.ints[3] = if v.perturbed { dim(t.nrows()) + 1 } else { 0 };
    }
    Status::from_result(&res)
}

fn qx_rust(p: &mut Problem) -> Status {
    qx_rust_common(p, false)
}

fn sx_rust(p: &mut Problem) -> Status {
    qx_rust_common(p, true)
}

fn qx_fortran_common(p: &mut Problem, discrete: bool) -> Status {
    let (_, tr) = pick(&TRANS, p.ints[0]);
    let (_, ul) = pick(&UPLO2, p.ints[1]);
    let ly = LYAP[p.ints[2] as usize];
    let [t, u, r] = &mut p.mats[..] else { unreachable!() };
    let n = t.ncols();
    let (mut nn, mut ldt, mut ldu, mut ldr, mut info) = (dim(n), ld(t), ld(u), ld(r), 0);
    let mut ferr = 0.0;
    let mut xanorm = p.scalars[0];
    let mut iwork = vec![0i32; (n * n).max(1)];
    let mut ldwork = dim((2 * n * n).max(3));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        let f = if discrete { ffi::sb03sx_ } else { ffi::sb03qx_ };
        f(&tr, &ul, &ly, &mut nn, &mut xanorm, t.as_ptr_mut(), &mut ldt, u.as_ptr_mut(), &mut ldu, r.as_ptr_mut(), &mut ldr, &mut ferr, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info >= 0 {
        p.scalars[1] = ferr;
        p.ints[3] = info;
        return Status::Ok;
    }
    Status::from_info(info)
}

fn qx_fortran(p: &mut Problem) -> Status {
    qx_fortran_common(p, false)
}

fn sx_fortran(p: &mut Problem) -> Status {
    qx_fortran_common(p, true)
}

/// Negative XANORM: Rust "XANORM", Fortran INFO = -5.
fn qx_bad_norm() -> Problem {
    let t = Mat::<f64>::identity(3, 3);
    Problem { mats: vec![t.clone(), t.clone(), t], scalars: vec![-1.0, 0.0], ints: vec![0, 0, 1, 0] }
}


// ---- SB03QY / SB03SY: mats = [T, U, X], scalars = [sep, thnorm], ints = [job, trana, lyapun, info] ----

fn qy_problem(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let (t, u) = schur(n, rng, discrete);
    let x = sym(rng, n, false);
    let ints = vec![rng.random_range(0..3), rng.random_range(0..2), rng.random_range(0..2), 0];
    Problem { mats: vec![t, u, x], scalars: vec![0.0, 0.0], ints }
}

fn qy_make(n: usize, rng: &mut SmallRng) -> Problem {
    qy_problem(n, rng, false)
}

fn sy_make(n: usize, rng: &mut SmallRng) -> Problem {
    qy_problem(n, rng, true)
}

fn qy_rust_common(p: &mut Problem, discrete: bool) -> Status {
    let (job, _) = pick(&QYJOB, p.ints[0]);
    let (trana, _) = pick(&TRANS, p.ints[1]);
    let [t, u, x] = &mut p.mats[..] else { unreachable!() };
    let uo = if p.ints[2] == 0 { Some(u.as_ref()) } else { None };
    let f = if discrete { sb03::sb03sy } else { sb03::sb03qy };
    let res = f(job, trana, t.as_ref(), uo, x.as_ref());
    if let Ok(v) = &res {
        p.scalars[0] = v.sep.unwrap_or(p.scalars[0]);
        p.scalars[1] = v.thnorm.unwrap_or(p.scalars[1]);
        p.ints[3] = if v.perturbed { dim(t.nrows()) + 1 } else { 0 };
    }
    Status::from_result(&res)
}

fn qy_rust(p: &mut Problem) -> Status {
    qy_rust_common(p, false)
}

fn sy_rust(p: &mut Problem) -> Status {
    qy_rust_common(p, true)
}

fn qy_fortran_common(p: &mut Problem, discrete: bool) -> Status {
    let (_, jb) = pick(&QYJOB, p.ints[0]);
    let (_, tr) = pick(&TRANS, p.ints[1]);
    let ly = LYAP[p.ints[2] as usize];
    let [t, u, x] = &mut p.mats[..] else { unreachable!() };
    let n = t.ncols();
    let (mut nn, mut ldt, mut ldu, mut ldx, mut info) = (dim(n), ld(t), ld(u), ld(x), 0);
    let (mut sep, mut thnorm) = (p.scalars[0], p.scalars[1]);
    let mut iwork = vec![0i32; (n * n).max(1)];
    let mut ldwork = dim((2 * n * n).max(3));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        let f = if discrete { ffi::sb03sy_ } else { ffi::sb03qy_ };
        f(&jb, &tr, &ly, &mut nn, t.as_ptr_mut(), &mut ldt, u.as_ptr_mut(), &mut ldu, x.as_ptr_mut(), &mut ldx, &mut sep, &mut thnorm, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info >= 0 {
        p.scalars = vec![sep, thnorm];
        p.ints[3] = info;
        return Status::Ok;
    }
    Status::from_info(info)
}

fn qy_fortran(p: &mut Problem) -> Status {
    qy_fortran_common(p, false)
}

fn sy_fortran(p: &mut Problem) -> Status {
    qy_fortran_common(p, true)
}


// ---- SB03RD: mats = [A, U, C, WR, WI], scalars = [scale, sep, ferr], ints = [job, fact, trana, info] ----

const RDJOB: [(sb03::Sb03rdJob, u8); 3] =
    [(sb03::Sb03rdJob::Solution, b'X'), (sb03::Sb03rdJob::Separation, b'S'), (sb03::Sb03rdJob::Both, b'B')];
const RDFACT: [(sb03::Sb03rdFact, u8); 2] = [(sb03::Sb03rdFact::NotFactored, b'N'), (sb03::Sb03rdFact::Factored, b'F')];

fn rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let fact = rng.random_range(0..2);
    let (a, u) = if fact == 1 { schur(n, rng, false) } else { (stable(n, rng, false), Mat::zeros(n, n)) };
    let c = sym(rng, n, false);
    let ints = vec![rng.random_range(0..3), fact, rng.random_range(0..2), 0];
    Problem { mats: vec![a, u, c, Mat::zeros(n, 1), Mat::zeros(n, 1)], scalars: vec![0.0; 3], ints }
}

fn rd_rust(p: &mut Problem) -> Status {
    let (job, _) = pick(&RDJOB, p.ints[0]);
    let (fact, _) = pick(&RDFACT, p.ints[1]);
    let (trana, _) = pick(&TRANS, p.ints[2]);
    let [a, u, c, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (mut vr, mut vi) = (vec![0.0; n], vec![0.0; n]);
    let res = sb03::sb03rd(job, fact, trana, a.as_mut(), u.as_mut(), c.as_mut(), &mut vr, &mut vi);
    if let Ok(v) = &res {
        if fact == sb03::Sb03rdFact::NotFactored {
            for i in 0..n {
                wr[(i, 0)] = vr[i];
                wi[(i, 0)] = vi[i];
            }
        }
        // Fortran sets SCALE only when it solves, or for N = 0.
        if job != sb03::Sb03rdJob::Separation || n == 0 {
            p.scalars[0] = v.scale;
        }
        p.scalars[1] = v.sep.unwrap_or(p.scalars[1]);
        p.scalars[2] = v.ferr.unwrap_or(p.scalars[2]);
        // INFO = N+1 is not recorded: the Fortran's second MB01RD call
        // overwrites INFO with 0, so the reference never reports it.
    }
    Status::from_result(&res)
}

fn rd_fortran(p: &mut Problem) -> Status {
    let (_, jb) = pick(&RDJOB, p.ints[0]);
    let (_, fc) = pick(&RDFACT, p.ints[1]);
    let (_, tr) = pick(&TRANS, p.ints[2]);
    let [a, u, c, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let n = a.ncols();
    let (mut nn, mut lda, mut ldu, mut ldc, mut info) = (dim(n), ld(a), ld(u), ld(c), 0);
    let (mut scale, mut sep, mut ferr) = (p.scalars[0], p.scalars[1], p.scalars[2]);
    let mut iwork = vec![0i32; (n * n).max(1)];
    let mut ldwork = dim((2 * n * n).max(3 * n).max(1) + 64 * n);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::sb03rd_(&jb, &fc, &tr, &mut nn, a.as_ptr_mut(), &mut lda, u.as_ptr_mut(), &mut ldu, c.as_ptr_mut(), &mut ldc, &mut scale, &mut sep, &mut ferr, wr.as_ptr_mut(), wi.as_ptr_mut(), iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info == 0 {
        p.scalars = vec![scale, sep, ferr];
    }
    Status::from_info(info)
}


/// Purpose: Compare only basis-independent outputs when SB03RD computes the Schur form itself.
/// Rationale: rlicot's DGEES and the reference LAPACK DGEES can return different (equally
/// valid) Schur forms for the same A (diagnosed: every FACT = 'N' mismatch disappears with
/// FACT = 'F'), so A, U, WR/WI and the SEP/FERR estimates taken in that basis differ.
/// The solution X and SCALE do not depend on the basis and are still compared.
/// Reference: plans/20261218_173616_complete-slicot-port.md
fn rd_clean(p: &mut Problem) {
    if p.ints[1] == 0 {
        for k in [0, 1, 3, 4] {
            p.mats[k].fill(0.0);
        }
        p.scalars[1] = 0.0;
        p.scalars[2] = 0.0;
    }
}
