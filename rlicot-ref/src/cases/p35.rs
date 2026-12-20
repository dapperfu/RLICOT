//! Comparison cases for port group p35 (routines ported in the 112-routine follow-up):
//! SB10AD, SB10FD.
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb10;

// tol_k: both routines chain SB10PD (SVDs), two Riccati solves (SB02RD) and the LU/Cholesky
// steps of SB10RD; the controller carries the Riccati condition numbers, and the la kernels
// reorder sums relative to reference BLAS. 65536 (the SB10QD bound) passes at 20 seeds for
// n up to 64 (the exact margin was not measured).
pub const CASES: &[Case] = &[
    Case { name: "sb10ad", illegal: &[sb10ad_bad_gamma as fn() -> Problem], make: sb10ad_make, rust: sb10ad_rust, fortran: sb10ad_fortran, tol_k: 65536.0, ..Case::DEFAULT },
    Case { name: "sb10fd", illegal: &[sb10fd_bad_gamma as fn() -> Problem], make: sb10fd_make, rust: sb10fd_rust, fortran: sb10fd_fortran, tol_k: 65536.0, ..Case::DEFAULT },
];

/// Plant [A, B, C, D] with stable shifted A and D12/D21 in the normalized shape plus noise
/// in D11/D22 (as in the SB10QD case), m = np = 5 with ncon = nmeas = 2 (n >= 2), else 3 with 1.
fn plant(n: usize, rng: &mut SmallRng) -> (Vec<Mat<f64>>, usize, usize) {
    let (m, np, ncon, nmeas) = if n >= 2 { (5, 5, 2, 2) } else { (3, 3, 1, 1) };
    let (m1, np1) = (m - ncon, np - nmeas);
    let mut a = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    for i in 0..n {
        a[(i, i)] -= 2.0;
    }
    let mut d = random_mat(rng, np, m) * 0.3;
    for i in 0..np1 {
        for j in 0..ncon {
            d[(i, m1 + j)] += if i == np1 - ncon + j { 1.0 } else { 0.0 };
        }
    }
    for i in 0..nmeas {
        for j in 0..m1 {
            d[(np1 + i, j)] += if j == m1 - nmeas + i { 1.0 } else { 0.0 };
        }
    }
    (vec![a, random_mat(rng, n, m), random_mat(rng, np, n), d], ncon, nmeas)
}

/// Column-major copy with leading dimension nrows (SB10AD reads D11 blocks with stride LDD
/// from its own NP-strided copy of D, so LDD must equal NP for the Fortran to be right).
fn packed(a: &Mat<f64>) -> Vec<f64> {
    (0..a.ncols()).flat_map(|j| (0..a.nrows()).map(move |i| a[(i, j)])).collect()
}

// ---- SB10FD: mats = [A, B, C, D, AK, BK, CK, DK]; ints = [ncon, nmeas]; scalars = [gamma, tol, rcond(4)] ----

fn sb10fd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (mut mats, ncon, nmeas) = plant(n, rng);
    mats.extend([Mat::zeros(n, n), Mat::zeros(n, nmeas), Mat::zeros(ncon, n), Mat::zeros(ncon, nmeas)]);
    Problem { mats, scalars: vec![20.0, 0.0, 0.0, 0.0, 0.0, 0.0], ints: vec![ncon as i32, nmeas as i32] }
}

fn sb10fd_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas, gamma, tol) = (p.ints[0] as usize, p.ints[1] as usize, p.scalars[0], p.scalars[1]);
    let [a, b, c, d, ak, bk, ck, dk] = mats_of(p) else { unreachable!() };
    let r = sb10::sb10fd(ncon, nmeas, gamma, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), tol);
    if let Ok(o) = &r {
        ak.copy_from(&o.ak);
        bk.copy_from(&o.bk);
        ck.copy_from(&o.ck);
        dk.copy_from(&o.dk);
        p.scalars[2..6].copy_from_slice(&o.rcond);
    }
    Status::from_result(&r)
}

/// Generous LDWORK: the Q-based upper bound of the SB10FD/SB10AD documentation, doubled.
fn lwork(n: usize, m: usize, np: usize) -> usize {
    let q = m.max(np);
    let t1 = (n + q) * (n + q + 6);
    let t2 = q * (q + n.max(q).max(5) + 1);
    let t3 = 2 * n * (n + 2 * q)
        + (4 * q * q + (2 * q).max(3 * n * n + (2 * n * q).max(10 * n * n + 12 * n + 5)))
            .max(q * (3 * n + 3 * q + (2 * n).max(4 * q + n.max(q))));
    let t4 = 2 * m * m + np * np + 2 * m * n + m * np + 2 * n * np + 4 * n * n + 10 * n;
    2 * (2 * q * (3 * q + 2 * n) + n * m + np * (n + m) + 1 + t1.max(t2).max(t3).max(t4)) + 64
}

fn sb10fd_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas, mut gamma, mut tol) = (p.ints[0], p.ints[1], p.scalars[0], p.scalars[1]);
    let [a, b, c, d, ak, bk, ck, dk] = mats_of(p) else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut np) = (dim(nn), dim(mm), dim(pp));
    let lw = lwork(nn, mm, pp);
    let mut ldwork = dim(lw);
    let mut dwork = vec![0.0; lw];
    let mut iwork = vec![0i32; (2 * nn.max(mm).max(pp)).max(nn * nn) + 1];
    let mut bwork = vec![0i32; 2 * nn + 1];
    let mut rcond = [0.0; 4];
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldak, mut ldbk, mut ldck, mut lddk, mut info) =
        (ld(a), ld(b), ld(c), ld(d), ld(ak), ld(bk), ld(ck), ld(dk), 0);
    unsafe {
        ffi::sb10fd_(&mut n, &mut m, &mut np, &mut ncon, &mut nmeas, &mut gamma, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(),
            &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, ak.as_ptr_mut(), &mut ldak, bk.as_ptr_mut(),
            &mut ldbk, ck.as_ptr_mut(), &mut ldck, dk.as_ptr_mut(), &mut lddk, rcond.as_mut_ptr(), &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut info);
    }
    if info == 0 {
        p.scalars[2..6].copy_from_slice(&rcond);
    }
    Status::from_info(info)
}

/// GAMMA < 0 is rejected by both sides.
fn sb10fd_bad_gamma() -> Problem {
    let mut p = sb10fd_make(3, &mut crate::rng(1));
    p.scalars[0] = -1.0;
    p
}

// ---- SB10AD: mats = [A, B, C, D, AK, BK, CK, DK, AC, BC, CC, DC]; ints = [job, ncon, nmeas];
//      scalars = [gamma (in/out), gtol, actol, rcond(4)] ----

fn sb10ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (mut mats, ncon, nmeas) = plant(n, rng);
    let (m1, np1) = (mats[1].ncols() - ncon, mats[2].nrows() - nmeas);
    let job = rng.random_range(1..=4);
    // D11 = 0 (so its SB10PD transform is 0 and GAMAMN = 0 on both sides): the Fortran puts
    // the singular values of the two D11 blocks at DWORK(IWS1) and DWORK(IWS2) with
    // IWS2 = IWD1 + NP1*M11, so the second DLACPY/DGESVD overwrites the first block's
    // sigma_max whenever M11 > 0 (here IWS1 = IWS2) and GAMAMN loses it. The Rust port uses
    // max of both, which gave a larger GAMAMN, another bisection start, and another GAMMA.
    mats[3].as_mut().submatrix_mut(0, 0, np1, m1).fill(0.0);
    mats.extend([
        Mat::zeros(n, n),
        Mat::zeros(n, nmeas),
        Mat::zeros(ncon, n),
        Mat::zeros(ncon, nmeas),
        Mat::zeros(2 * n, 2 * n),
        Mat::zeros(2 * n, m1),
        Mat::zeros(np1, 2 * n),
        Mat::zeros(np1, m1),
    ]);
    // GTOL = 1 stops the bisection well above the optimal gamma: with GTOL = 0.05, n = 17 seed 7
    // ended where the controller is ill conditioned and AK differed by 0.2 (one stability
    // decision or rounding at the edge). JOB = 2 then steps by 1 from gamma = 5.
    Problem { mats, scalars: vec![5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], ints: vec![job, ncon as i32, nmeas as i32] }
}

fn sb10ad_job(job: i32) -> sb10::Sb10adJob {
    match job {
        1 => sb10::Sb10adJob::Bisection,
        2 => sb10::Sb10adJob::Scan,
        3 => sb10::Sb10adJob::Combined,
        _ => sb10::Sb10adJob::Suboptimal,
    }
}

fn sb10ad_rust(p: &mut Problem) -> Status {
    let (job, ncon, nmeas) = (sb10ad_job(p.ints[0]), p.ints[1] as usize, p.ints[2] as usize);
    let (gamma, gtol, actol) = (p.scalars[0], p.scalars[1], p.scalars[2]);
    let [a, b, c, d, ak, bk, ck, dk, ac, bc, cc, dc] = mats_of(p) else { unreachable!() };
    let r = sb10::sb10ad(job, ncon, nmeas, gamma, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), gtol, actol);
    if let Ok(o) = &r {
        ak.copy_from(&o.ak);
        bk.copy_from(&o.bk);
        ck.copy_from(&o.ck);
        dk.copy_from(&o.dk);
        ac.copy_from(&o.ac);
        bc.copy_from(&o.bc);
        cc.copy_from(&o.cc);
        dc.copy_from(&o.dc);
        p.scalars[0] = o.gamma;
        p.scalars[3..7].copy_from_slice(&o.rcond);
    }
    Status::from_result(&r)
}

fn sb10ad_fortran(p: &mut Problem) -> Status {
    let (mut job, mut ncon, mut nmeas) = (p.ints[0], p.ints[1], p.ints[2]);
    let (mut gamma, mut gtol, mut actol) = (p.scalars[0], p.scalars[1], p.scalars[2]);
    let [a, b, c, d, ak, bk, ck, dk, ac, bc, cc, dc] = mats_of(p) else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut np) = (dim(nn), dim(mm), dim(pp));
    let lw = lwork(nn, mm, pp);
    let mut ldwork = dim(lw);
    let mut dwork = vec![0.0; lw];
    let li = (2 * nn.max(mm).max(pp)).max(nn * nn).max(1);
    let mut liwork = dim(li);
    let mut iwork = vec![0i32; li];
    let lb = (2 * nn).max(1);
    let mut lbwork = dim(lb);
    let mut bwork = vec![0i32; lb];
    let mut rcond = [0.0; 4];
    let mut dp = packed(d);
    let mut ldd = dim(pp.max(1));
    let (mut lda, mut ldb, mut ldc, mut ldak, mut ldbk, mut ldck, mut lddk) = (ld(a), ld(b), ld(c), ld(ak), ld(bk), ld(ck), ld(dk));
    let (mut ldac, mut ldbc, mut ldcc, mut lddc, mut info) = (ld(ac), ld(bc), ld(cc), ld(dc), 0);
    unsafe {
        ffi::sb10ad_(&mut job, &mut n, &mut m, &mut np, &mut ncon, &mut nmeas, &mut gamma, a.as_ptr_mut(), &mut lda,
            b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, dp.as_mut_ptr(), &mut ldd, ak.as_ptr_mut(), &mut ldak,
            bk.as_ptr_mut(), &mut ldbk, ck.as_ptr_mut(), &mut ldck, dk.as_ptr_mut(), &mut lddk, ac.as_ptr_mut(), &mut ldac,
            bc.as_ptr_mut(), &mut ldbc, cc.as_ptr_mut(), &mut ldcc, dc.as_ptr_mut(), &mut lddc, rcond.as_mut_ptr(),
            &mut gtol, &mut actol, iwork.as_mut_ptr(), &mut liwork, dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(),
            &mut lbwork, &mut info);
    }
    if info == 0 {
        p.scalars[0] = gamma;
        p.scalars[3..7].copy_from_slice(&rcond);
    }
    Status::from_info(info)
}

/// GAMMA < 0 is rejected by both sides.
fn sb10ad_bad_gamma() -> Problem {
    let mut p = sb10ad_make(3, &mut crate::rng(1));
    p.scalars[0] = -1.0;
    p
}
