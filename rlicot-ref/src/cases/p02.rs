//! Comparison cases for port group p02 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::m::mb02::{self, JdJob, RankCond};
use rlicot::m::mb04::{self, JobQz, Mb04vdMode};
use rlicot::m::mb05::{self, Mb05myBalance};
use rlicot::m::md03;

const JOBQZ: [(JobQz, u8); 3] = [(JobQz::None, b'N'), (JobQz::Init, b'I'), (JobQz::Update, b'U')];
const MODES: [(Mb04vdMode, u8); 3] = [(Mb04vdMode::Basic, b'B'), (Mb04vdMode::Triangular, b'T'), (Mb04vdMode::Separate, b'S')];

/// Random m x n matrix of rank at most r.
fn low_rank(rng: &mut SmallRng, m: usize, n: usize, r: usize) -> Mat<f64> {
    let x = random_mat(rng, m, r);
    let y = random_mat(rng, r, n);
    &x * &y
}

/// A singular pencil with E in column echelon form (Rust MB04UD), so both sides start alike.
fn echelon_pencil(n: usize, rng: &mut SmallRng) -> (Mat<f64>, Mat<f64>, usize, Vec<isize>) {
    let (m, nn) = (n, n + 1 + n / 3);
    let mut a = low_rank(rng, m, nn, n.saturating_sub(1).max(n / 2));
    let mut e = low_rank(rng, m, nn, n / 2);
    let mut q = Mat::<f64>::zeros(m, m);
    let mut z = Mat::<f64>::zeros(nn, nn);
    let (ranke, istair) = mb04::mb04ud(JobQz::None, JobQz::None, a.as_mut(), e.as_mut(), q.as_mut(), z.as_mut(), 0.0).unwrap();
    (a, e, ranke, istair)
}

// ---- MB04VD: staircase form. mats = [A, E, Q, Z]; ints = [mode, jobq, jobz, ranke, istair.. | outputs] ----

/// Purpose: Rank tolerance passed to both MB04VD implementations.
/// Rationale: gdb on n = 5 seed = 0 showed the default tolerance (eps * max norm, 2.5e-16) deciding
/// a 2.2e-16 pivot of the low-rank test pencil: a rounding-level coin toss that gave Rust 2 blocks and
/// Fortran 3. The pencil's true pivots are O(0.1..1) and its zero directions O(1e-16), so 1e-10 separates them.
/// Reference: Req: SRS-VERIF-001, plans/20261219_194558_debug-mb04vd-mb04ty-sb08cd.md
const MB04VD_TOL: f64 = 1e-10;

fn mb04vd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (a, e, ranke, istair) = echelon_pencil(n, rng);
    let (m, nn) = a.shape();
    let mut ints = vec![rng.random_range(0..3), rng.random_range(0..3), rng.random_range(0..3), ranke as i32];
    ints.extend(istair.iter().map(|&s| s as i32));
    Problem { mats: vec![a, e, random_mat(rng, m, m), random_mat(rng, nn, nn)], ints, ..Default::default() }
}

fn mb04vd_rust(p: &mut Problem) -> Status {
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let m = a.nrows();
    let mut istair: Vec<isize> = p.ints[4..4 + m].iter().map(|&s| s as isize).collect();
    let r = mb04::mb04vd(
        MODES[p.ints[0] as usize].0,
        JOBQZ[p.ints[1] as usize].0,
        JOBQZ[p.ints[2] as usize].0,
        p.ints[3] as usize,
        a.as_mut(),
        e.as_mut(),
        q.as_mut(),
        z.as_mut(),
        &mut istair,
        MB04VD_TOL,
    );
    let st = Status::from_result(&r);
    if let Ok(r) = r {
        p.ints.extend([r.imuk.len() as i32, r.imuk0.len() as i32]);
        p.ints.extend(r.imuk.iter().chain(&r.inuk).chain(&r.imuk0).chain(&r.mnei).map(|&v| v as i32));
    }
    st
}

fn mb04vd_fortran(p: &mut Problem) -> Status {
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let (m, n) = a.shape();
    let mut istair: Vec<i32> = p.ints[4..4 + m].to_vec();
    istair.push(0);
    let len = n.max(m + 1) + 1;
    let (mut imuk, mut inuk, mut imuk0, mut iwork) = (vec![0i32; len], vec![0i32; len], vec![0i32; len], vec![0i32; len]);
    let mut mnei = [0i32; 3];
    let (mut mm, mut nn, mut ranke, mut lda, mut lde, mut ldq, mut ldz) = (dim(m), dim(n), p.ints[3], ld(a), ld(e), ld(q), ld(z));
    let (mut nblcks, mut nblcki, mut info, mut tol) = (0, 0, 0, MB04VD_TOL);
    unsafe {
        ffi::mb04vd_(
            &MODES[p.ints[0] as usize].1,
            &JOBQZ[p.ints[1] as usize].1,
            &JOBQZ[p.ints[2] as usize].1,
            &mut mm,
            &mut nn,
            &mut ranke,
            a.as_ptr_mut(),
            &mut lda,
            e.as_ptr_mut(),
            &mut lde,
            q.as_ptr_mut(),
            &mut ldq,
            z.as_ptr_mut(),
            &mut ldz,
            istair.as_mut_ptr(),
            &mut nblcks,
            &mut nblcki,
            imuk.as_mut_ptr(),
            inuk.as_mut_ptr(),
            imuk0.as_mut_ptr(),
            mnei.as_mut_ptr(),
            &mut tol,
            iwork.as_mut_ptr(),
            &mut info,
            1,
            1,
            1,
        );
    }
    if info == 0 {
        let (nb, ni) = (nblcks as usize, nblcki as usize);
        p.ints.extend([nblcks, nblcki]);
        p.ints.extend(imuk[..nb].iter().chain(&inuk[..nb]).chain(&imuk0[..ni]).chain(&mnei));
    }
    Status::from_info(info)
}

// ---- MB04TX: separate eps/inf parts. mats = [A, E, Q, Z]; ints = [updq, updz, nblcks, inuk.., imuk.. | outputs] ----

fn mb04tx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (mut a, mut e, ranke, mut istair) = echelon_pencil(n, rng);
    let (m, nn) = a.shape();
    let mut q = Mat::<f64>::zeros(m, m);
    let mut z = Mat::<f64>::zeros(nn, nn);
    let r = mb04::mb04vd(Mb04vdMode::Triangular, JobQz::None, JobQz::None, ranke, a.as_mut(), e.as_mut(), q.as_mut(), z.as_mut(), &mut istair, 0.0).unwrap();
    let mut ints = vec![rng.random_range(0..2), rng.random_range(0..2), r.imuk.len() as i32];
    ints.extend(r.inuk.iter().chain(&r.imuk).map(|&v| v as i32));
    Problem { mats: vec![a, e, random_mat(rng, m, m), random_mat(rng, nn, nn)], ints, ..Default::default() }
}

fn mb04tx_rust(p: &mut Problem) -> Status {
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let nb0 = p.ints[2] as usize;
    let mut inuk: Vec<usize> = p.ints[3..3 + nb0].iter().map(|&v| v as usize).collect();
    let mut imuk: Vec<usize> = p.ints[3 + nb0..3 + 2 * nb0].iter().map(|&v| v as usize).collect();
    let mut nb = nb0;
    let (qo, zo) = ((p.ints[0] == 1).then(|| q.as_mut()), (p.ints[1] == 1).then(|| z.as_mut()));
    let r = mb04::mb04tx(&mut nb, &mut inuk, &mut imuk, a.as_mut(), e.as_mut(), qo, zo);
    let st = Status::from_result(&r);
    if let Ok(mnei) = r {
        p.ints.push(nb as i32);
        p.ints.extend(mnei.iter().chain(&inuk).chain(&imuk).map(|&v| v as i32));
    }
    st
}

fn mb04tx_fortran(p: &mut Problem) -> Status {
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let nb0 = p.ints[2] as usize;
    let mut inuk = p.ints[3..3 + nb0].to_vec();
    let mut imuk = p.ints[3 + nb0..3 + 2 * nb0].to_vec();
    inuk.push(0);
    imuk.push(0);
    let (mut updq, mut updz, mut nb) = (p.ints[0], p.ints[1], nb0 as i32);
    let (mut m, mut n, mut lda, mut lde, mut ldq, mut ldz) = (dim(a.nrows()), dim(a.ncols()), ld(a), ld(e), ld(q), ld(z));
    let mut mnei = [0i32; 4];
    unsafe {
        ffi::mb04tx_(
            &mut updq,
            &mut updz,
            &mut m,
            &mut n,
            &mut nb,
            inuk.as_mut_ptr(),
            imuk.as_mut_ptr(),
            a.as_ptr_mut(),
            &mut lda,
            e.as_ptr_mut(),
            &mut lde,
            q.as_ptr_mut(),
            &mut ldq,
            z.as_ptr_mut(),
            &mut ldz,
            mnei.as_mut_ptr(),
        );
    }
    p.ints.push(nb);
    p.ints.extend(mnei.iter().chain(&inuk[..nb0]).chain(&imuk[..nb0]));
    Status::Ok
}

// ---- MB04YD: bidiagonal splitting. mats = [q, e, U, V]; scalars = [theta]; ints = [mode, jobu, jobv, rank, m, n, inul.. | iwarn] ----

fn mb04yd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, nn) = (n, n + n / 3);
    let p = m.min(nn);
    let mode = rng.random_range(0..2);
    let rank = if mode == 0 { rng.random_range(0..=p) as i32 } else { -1 };
    let mut ints = vec![mode, rng.random_range(0..3), rng.random_range(0..3), rank, m as i32, nn as i32];
    ints.extend(std::iter::repeat_n(0, p));
    Problem {
        mats: vec![random_mat(rng, p, 1), random_mat(rng, p.saturating_sub(1), 1), random_mat(rng, m, p), random_mat(rng, nn, p)],
        scalars: vec![if mode == 0 { -1.0 } else { rng.random_range(0.0..1.0) }],
        ints,
    }
}

fn mb04yd_rust(p: &mut Problem) -> Status {
    let [q, e, u, v] = &mut p.mats[..] else { unreachable!() };
    let (m, n) = (p.ints[4] as usize, p.ints[5] as usize);
    let pp = m.min(n);
    let mut qv: Vec<f64> = (0..pp).map(|i| q[(i, 0)]).collect();
    let mut ev: Vec<f64> = (0..pp.saturating_sub(1)).map(|i| e[(i, 0)]).collect();
    let mut inul: Vec<bool> = p.ints[6..6 + pp].iter().map(|&b| b != 0).collect();
    let rank = (p.ints[0] == 0).then_some(p.ints[3] as usize);
    let r = mb04::mb04yd(
        JOBQZ[p.ints[1] as usize].0,
        JOBQZ[p.ints[2] as usize].0,
        m,
        n,
        rank,
        p.scalars[0],
        &mut qv,
        &mut ev,
        u.as_mut(),
        v.as_mut(),
        &mut inul,
        0.0,
        0.0,
    );
    let st = Status::from_result(&r);
    if let Ok(r) = r {
        for i in 0..pp {
            q[(i, 0)] = qv[i];
            p.ints[6 + i] = inul[i] as i32;
        }
        for i in 0..ev.len() {
            e[(i, 0)] = ev[i];
        }
        p.ints[3] = r.rank as i32;
        p.scalars[0] = r.theta;
        p.ints.push(r.iwarn);
    }
    st
}

fn mb04yd_fortran(p: &mut Problem) -> Status {
    let [q, e, u, v] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n) = (p.ints[4], p.ints[5]);
    let pp = m.min(n) as usize;
    let mut inul: Vec<i32> = p.ints[6..6 + pp].to_vec();
    inul.push(0);
    let mut ev: Vec<f64> = (0..pp.saturating_sub(1)).map(|i| e[(i, 0)]).collect();
    ev.push(0.0);
    let mut qv: Vec<f64> = (0..pp).map(|i| q[(i, 0)]).collect();
    qv.push(0.0);
    let mut ldwork = (6 * pp as i32).max(1);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut rank, mut theta, mut tol, mut reltol) = (p.ints[3], p.scalars[0], 0.0, 0.0);
    let (mut ldu, mut ldv, mut iwarn, mut info) = (ld(u), ld(v), 0, 0);
    unsafe {
        ffi::mb04yd_(
            &JOBQZ[p.ints[1] as usize].1,
            &JOBQZ[p.ints[2] as usize].1,
            &mut m,
            &mut n,
            &mut rank,
            &mut theta,
            qv.as_mut_ptr(),
            ev.as_mut_ptr(),
            u.as_ptr_mut(),
            &mut ldu,
            v.as_ptr_mut(),
            &mut ldv,
            inul.as_mut_ptr(),
            &mut tol,
            &mut reltol,
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut iwarn,
            &mut info,
            1,
            1,
        );
    }
    if info == 0 {
        for i in 0..pp {
            q[(i, 0)] = qv[i];
            p.ints[6 + i] = (inul[i] != 0) as i32;
        }
        for i in 0..pp.saturating_sub(1) {
            e[(i, 0)] = ev[i];
        }
        p.ints[3] = rank;
        p.scalars[0] = theta;
        p.ints.push(iwarn);
    }
    Status::from_info(info)
}

fn mb04yd_bad_rank() -> Problem {
    let mut p = mb04yd_make(3, &mut crate::rng(2));
    p.ints[0] = 0;
    p.ints[3] = 4;
    p
}

// ---- MB05MY: Schur form and eigenvectors. mats = [A, R, Q]; scalars = [wr, wi, scale]; ints = [balanc] ----

const BALANC: [(Mb05myBalance, u8); 2] = [(Mb05myBalance::None, b'N'), (Mb05myBalance::Scale, b'S')];

fn mb05my_make(n: usize, rng: &mut SmallRng) -> Problem {
    let a = random_mat(rng, n, n);
    // BALANC = 'N' only: the port's DGEBAL is the LAPACK 3.0 form (1-norms, powers
    // of 8) behind the SLICOT example results, while the linked reference LAPACK
    // 3.12 balances with 2-norms and powers of 2, so 'S' differs by design.
    Problem { mats: vec![a, Mat::zeros(n, n), Mat::zeros(n, n)], ints: vec![0], ..Default::default() }
}

/// The shared DLAHQR port (src/la/dgees.rs `lahqr`, with hypot-based DLARFG
/// and DLANV2 rounding) can converge to a different but equally valid real
/// Schur form than reference LAPACK 3.12 (Schur vectors negated, or a 2x2 block
/// standardized with a rotation by 90 degrees). So instead of T, R and Q this
/// compares, per side, `Q T Q'` (which must equal the input A) and the
/// eigenvector residual `T R - R Lambda` (which must vanish); the eigenvalues
/// (scalars) are compared directly.
fn mb05my_clean(p: &mut Problem) {
    let n = p.mats[0].nrows();
    if p.scalars.len() < 2 * n {
        return;
    }
    let (t, r, q) = (&p.mats[0], &p.mats[1], &p.mats[2]);
    let (wr, wi) = (&p.scalars[..n], &p.scalars[n..2 * n]);
    let rec: Mat<f64> = q * t * q.transpose();
    let tr: Mat<f64> = t * r;
    let mut res = Mat::<f64>::zeros(n, n);
    let mut j = 0;
    while j < n {
        if wi[j] == 0.0 {
            for i in 0..n {
                res[(i, j)] = tr[(i, j)] - wr[j] * r[(i, j)];
            }
            j += 1;
        } else {
            for i in 0..n {
                res[(i, j)] = tr[(i, j)] - (wr[j] * r[(i, j)] - wi[j] * r[(i, j + 1)]);
                res[(i, j + 1)] = tr[(i, j + 1)] - (wi[j] * r[(i, j)] + wr[j] * r[(i, j + 1)]);
            }
            j += 2;
        }
    }
    p.mats = vec![rec, res];
}

fn mb05my_rust(p: &mut Problem) -> Status {
    let [a, r, q] = &mut p.mats[..] else { unreachable!() };
    let res = mb05::mb05my(BALANC[p.ints[0] as usize].0, a.as_mut(), r.as_mut(), q.as_mut());
    let st = Status::from_result(&res);
    if let Ok(o) = res {
        p.scalars = o.wr.iter().chain(&o.wi).chain(&o.scale).copied().collect();
    }
    st
}

fn mb05my_fortran(p: &mut Problem) -> Status {
    let [a, r, q] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (mut wr, mut wi) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let mut ldwork = dim((4 * n).max(1) + 64 * n + 1);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut nn, mut lda, mut ldr, mut ldq, mut info) = (dim(n), ld(a), ld(r), ld(q), 0);
    let bal = BALANC[p.ints[0] as usize];
    unsafe {
        ffi::mb05my_(&bal.1, &mut nn, a.as_ptr_mut(), &mut lda, wr.as_mut_ptr(), wi.as_mut_ptr(), r.as_ptr_mut(), &mut ldr, q.as_ptr_mut(), &mut ldq, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    if info == 0 {
        let scale: Vec<f64> = if bal.0 == Mb05myBalance::Scale { dwork[1..=n].to_vec() } else { vec![1.0; n] };
        p.scalars = wr[..n].iter().chain(&wi[..n]).chain(&scale).copied().collect();
    }
    Status::from_info(info)
}

// ---- MD03BY: Levenberg-Marquardt parameter. mats = [R, diag, qtb, x, rx, sdiag]; scalars = [delta, par]; ints = [cond, rank, ipvt..] ----

fn md03by_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut r = random_mat(rng, n, n);
    for j in 0..n {
        for i in j + 1..n {
            r[(i, j)] = 0.0;
        }
        r[(j, j)] += 2f64.copysign(r[(j, j)]);
    }
    let cond = rng.random_range(0..3);
    if cond == 1 && n > 1 && rng.random_range(0..2) == 0 {
        r[(n - 1, n - 1)] = 0.0;
    }
    let rank = if cond == 2 { rng.random_range(0..=n) as i32 } else { 0 };
    let mut perm: Vec<i32> = (0..n as i32).collect();
    for i in (1..n).rev() {
        perm.swap(i, rng.random_range(0..=i));
    }
    let diag = Mat::from_fn(n, 1, |_, _| rng.random_range(0.5..2.0));
    let qtb = random_mat(rng, n, 1);
    let mut ints = vec![cond, rank];
    ints.extend(perm);
    Problem {
        mats: vec![r, diag, qtb, Mat::zeros(n, 1), Mat::zeros(n, 1), Mat::zeros(n, 1)],
        scalars: vec![rng.random_range(0.01..1.0), rng.random_range(0.0..0.5)],
        ints,
    }
}

const MD03COND: [u8; 3] = [b'E', b'N', b'U'];

fn md03by_rust(p: &mut Problem) -> Status {
    let [r, diag, qtb, x, rx, sd] = &mut p.mats[..] else { unreachable!() };
    let n = r.nrows();
    let cond = match p.ints[0] {
        0 => RankCond::Estimate,
        1 => RankCond::ZeroDiagonal,
        _ => RankCond::Use(p.ints[1] as usize),
    };
    let ipvt: Vec<usize> = p.ints[2..2 + n].iter().map(|&v| v as usize).collect();
    let dg: Vec<f64> = (0..n).map(|i| diag[(i, 0)]).collect();
    let qb: Vec<f64> = (0..n).map(|i| qtb[(i, 0)]).collect();
    let res = md03::md03by(cond, r.as_mut(), &ipvt, &dg, &qb, p.scalars[0], p.scalars[1], 0.0);
    let st = Status::from_result(&res);
    if let Ok(o) = res {
        for i in 0..n {
            x[(i, 0)] = o.x[i];
            rx[(i, 0)] = o.rx[i];
            sd[(i, 0)] = o.sdiag[i];
        }
        p.scalars[1] = o.par;
        p.ints[1] = o.rank as i32;
    }
    st
}

fn md03by_fortran(p: &mut Problem) -> Status {
    let [r, diag, qtb, x, rx, sd] = &mut p.mats[..] else { unreachable!() };
    let n = r.nrows();
    let mut ipvt: Vec<i32> = p.ints[2..2 + n].iter().map(|&v| v + 1).collect();
    ipvt.push(0);
    let mut ldwork = dim((4 * n).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut nn, mut ldr, mut rank, mut info) = (dim(n), ld(r), p.ints[1], 0);
    let (mut delta, mut par, mut tol) = (p.scalars[0], p.scalars[1], 0.0);
    unsafe {
        ffi::md03by_(
            &MD03COND[p.ints[0] as usize],
            &mut nn,
            r.as_ptr_mut(),
            &mut ldr,
            ipvt.as_mut_ptr(),
            diag.as_ptr_mut(),
            qtb.as_ptr_mut(),
            &mut delta,
            &mut par,
            &mut rank,
            x.as_ptr_mut(),
            rx.as_ptr_mut(),
            &mut tol,
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
            1,
        );
    }
    if info == 0 {
        for i in 0..n {
            sd[(i, 0)] = dwork[i];
        }
        p.scalars[1] = par;
        p.ints[1] = rank;
    }
    Status::from_info(info)
}

fn md03by_bad_delta() -> Problem {
    let mut p = md03by_make(3, &mut crate::rng(3));
    p.scalars[0] = 0.0;
    p
}


// The hyperbolic (Schur) steps amplify rounding differences (Householder and
// norm routines are not bitwise identical to reference LAPACK), hence tol_k 2048
// (worst seen: 1.2e-12 in Q for a 6x6 T, n=5 seed=18).
// ---- MB02JX: low rank block Toeplitz QR. mats = [TC, TR, Q, R]; ints = [job, k, l, m, n | rnk, jpvt..]; scalars = [tol1, tol2] ----

fn mb02jx_make(s: usize, rng: &mut SmallRng) -> Problem {
    let (k, l) = (1 + s % 3, 1 + (s / 2) % 3);
    let (m, n) = (1 + s / 3, 1 + s / 4);
    let tc = random_mat(rng, m * k, l);
    let tr = random_mat(rng, k, (n - 1) * l);
    Problem { mats: vec![tc, tr], ints: vec![rng.random_range(0..2), k as i32, l as i32, m as i32, n as i32], scalars: vec![] }
}

fn mb02jx_rust(p: &mut Problem) -> Status {
    let (k, l, m, n) = (p.ints[1] as usize, p.ints[2] as usize, p.ints[3] as usize, p.ints[4] as usize);
    let job = if p.ints[0] == 0 { JdJob::Q } else { JdJob::R };
    let r = mb02::mb02jx(job, k, l, m, n, p.mats[0].as_ref(), p.mats[1].as_ref(), -1.0, -1.0);
    let st = Status::from_result(&r);
    if let Ok(o) = r {
        p.ints.push(o.rnk as i32);
        p.ints.extend(o.jpvt.iter().map(|&j| j as i32 + 1));
        p.mats.push(o.q.unwrap_or_else(|| Mat::zeros(0, 0)));
        p.mats.push(o.r);
        p.scalars = vec![o.tol1, o.tol2];
    }
    st
}

fn mb02jx_fortran(p: &mut Problem) -> Status {
    let (k, l, m, n) = (p.ints[1] as usize, p.ints[2] as usize, p.ints[3] as usize, p.ints[4] as usize);
    let compq = p.ints[0] == 0;
    let (mk, nl) = (m * k, n * l);
    let cols = mk.min(nl) + 3 * l + 2 * k + 2;
    let mut q = Mat::<f64>::zeros(mk.max(1), cols);
    let mut r = Mat::<f64>::zeros(nl.max(1), cols);
    let mut jpvt = vec![0i32; mk.min(nl) + l + 1];
    let nm1l = n.saturating_sub(1) * l;
    let need = if compq { (mk + nm1l) * (l + 2 * k) + 9 * l + mk.max(nm1l) } else { (nm1l * (l + 2 * k + 1) + 9 * l).max(mk * (l + 1) + l) };
    let mut ldwork = dim(need.max(3) * 2 + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    let [tc, tr] = &mut p.mats[..] else { unreachable!() };
    let (mut kk, mut ll, mut mm, mut nn) = (k as i32, l as i32, m as i32, n as i32);
    let (mut ldtc, mut ldtr, mut ldq, mut ldr) = (ld(tc), ld(tr).max(dim(k.max(1))), ld(&q), ld(&r));
    let (mut rnk, mut tol1, mut tol2, mut info) = (0, -1.0, -1.0, 0);
    let job = if compq { b'Q' } else { b'R' };
    unsafe {
        ffi::mb02jx_(
            &job,
            &mut kk,
            &mut ll,
            &mut mm,
            &mut nn,
            tc.as_ptr_mut(),
            &mut ldtc,
            tr.as_ptr_mut(),
            &mut ldtr,
            &mut rnk,
            q.as_ptr_mut(),
            &mut ldq,
            r.as_ptr_mut(),
            &mut ldr,
            jpvt.as_mut_ptr(),
            &mut tol1,
            &mut tol2,
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
            1,
        );
    }
    if info == 0 {
        let rk = rnk as usize;
        p.ints.push(rnk);
        p.ints.extend(&jpvt[..mk.min(nl)]);
        p.mats.push(if compq { q.submatrix(0, 0, mk, rk).to_owned() } else { Mat::zeros(0, 0) });
        p.mats.push(r.submatrix(0, 0, nl, rk).to_owned());
        p.scalars = vec![dwork[1], dwork[2]];
    }
    Status::from_info(info)
}

pub const CASES: &[Case] = &[
    Case { name: "mb04vd", sizes: &[8, 64], make: mb04vd_make, rust: mb04vd_rust, fortran: mb04vd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb04tx", sizes: &[8, 64], make: mb04tx_make, rust: mb04tx_rust, fortran: mb04tx_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "mb04yd", illegal: &[mb04yd_bad_rank], make: mb04yd_make, rust: mb04yd_rust, fortran: mb04yd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb05my", sizes: &[8, 64], make: mb05my_make, rust: mb05my_rust, fortran: mb05my_fortran, clean: mb05my_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02jx", sizes: &[8, 64], make: mb02jx_make, rust: mb02jx_rust, fortran: mb02jx_fortran, tol_k: 2048.0, ..Case::DEFAULT },
    Case { name: "md03by", illegal: &[md03by_bad_delta], make: md03by_make, rust: md03by_rust, fortran: md03by_fortran, tol_k: 64.0, ..Case::DEFAULT },
];
