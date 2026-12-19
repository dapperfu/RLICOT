//! Comparison cases for port group p25 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab09::{self, Ab09axJob, Ab09fdFact, Ab09fdJobcf, Ab09fdResult, OrdSel, ReductionJob};

/// Purpose: The comparison cases of group p25.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "ab09fd", sizes: SIZES, make: cf_make, rust: ab09fd_rust, fortran: ab09fd_fortran, clean: cf_clean, illegal: &[cf_bad_alpha, cf_bad_nr], tol_k: 1e4, ..Case::DEFAULT },
    Case { name: "ab09gd", sizes: SIZES, make: cf_make, rust: ab09gd_rust, fortran: ab09gd_fortran, clean: gd_clean, illegal: &[cf_bad_alpha, cf_bad_nr, gd_bad_tol2], tol_k: 1e4, ..Case::DEFAULT },
    Case { name: "ab09hx", sizes: SIZES, make: hx_make, rust: ab09hx_rust, fortran: ab09hx_fortran, clean: hx_clean, illegal: &[hx_bad_p], tol_k: 1e4, ..Case::DEFAULT },
];

const SIZES: &[usize] = &[4, 8, 16];
const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const JOBCF: [(Ab09fdJobcf, u8); 2] = [(Ab09fdJobcf::Left, b'L'), (Ab09fdJobcf::Right, b'R')];
const FACT: [(Ab09fdFact, u8); 2] = [(Ab09fdFact::Stability, b'S'), (Ab09fdFact::Inner, b'I')];
const JOBMR: [(Ab09axJob, u8); 2] = [(Ab09axJob::Balanced, b'B'), (Ab09axJob::BalancingFree, b'N')];
const EQUIL: [(bool, u8); 2] = [(false, b'N'), (true, b'S')];
const ORDSEL: [(OrdSel, u8); 2] = [(OrdSel::Fixed, b'F'), (OrdSel::Auto, b'A')];
const HXJOB: [(ReductionJob, u8); 4] =
    [(ReductionJob::Bta, b'B'), (ReductionJob::BtaFree, b'F'), (ReductionJob::Spa, b'S'), (ReductionJob::SpaFree, b'P')];

fn work(n: usize, m: usize, p: usize) -> usize {
    20 * (n + m + p + 2) * (n + m + p + 2) + 200
}

/// Purpose: Basis-independent view of a reduced model: Markov parameters C*A^k*B, k = 0..2.
/// Rationale: The reduced state coordinates come from SVD and Schur bases that differ
/// between the implementations by signs (and, for the balancing-free method, by any
/// nonsingular transformation), while the transfer function is unique.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn markov(a: &Mat<f64>, b: &Mat<f64>, c: &Mat<f64>, nr: usize) -> Vec<Mat<f64>> {
    let ar = a.as_ref().submatrix(0, 0, nr, nr).to_owned();
    let mut x = b.as_ref().subrows(0, nr).to_owned();
    let cr = c.as_ref().subcols(0, nr).to_owned();
    let mut out = Vec::new();
    for _ in 0..3 {
        out.push(&cr * &x);
        x = &ar * &x;
    }
    out
}

// ---- AB09FD / AB09GD. mats = [A, B, C, D]; ints = [dico, jobcf, fact, jobmr, equil, ordsel, nr] + [nr, nq, nminr, iwarn];
//      scalars = [alpha, tol1, tol2, tol3]; outputs append HSV (nq x 1) to mats. ----

fn cf_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(1..=3usize), rng.random_range(1..=3usize));
    let ints = modes(rng, &[2, 2, 2, 2, 2, 2]);
    let dico = ints[0];
    // Spectrum in a disc of radius about 1.1, shifted (continuous) so only a few poles are
    // unstable: moving many unstable poles by pole assignment is ill-conditioned at n = 64
    // and both factorizations then differ by about 1e-7 relative.
    let mut a = random_mat(rng, n, n) * (1.1 * (3.0 / n.max(1) as f64).sqrt());
    if dico == 0 {
        for k in 0..n {
            a[(k, k)] -= 0.8;
        }
    }
    let alpha = if dico == 1 { rng.random_range(0.1..0.9) } else { -rng.random_range(0.1..1.0) };
    // Thresholds well above rounding: states kept near the HSV floor make both reduced models ill-conditioned.
    let tol1 = if rng.random_bool(0.5) { 1e-2 } else { 1e-1 };
    // TOL2 = 1e-2: with 1e-4 the SPA residualisation of the states between NR and NMINR is
    // ill-conditioned at n = 64 and the two AB09GD results differed by up to 0.15.
    let tol2 = 1e-2;
    let mut ints = ints;
    ints.push(rng.random_range(0..=n.min(3) as i32));
    Problem {
        mats: vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m)],
        scalars: vec![alpha, tol1, tol2, 0.0],
        ints,
    }
}

fn cf_push(pr: &mut Problem, r: &Result<Ab09fdResult, rlicot::Error>) -> Status {
    if let Ok(x) = r {
        pr.ints.extend([x.nr as i32, x.nq as i32, x.nminr as i32, x.iwarn]);
        pr.mats.push(Mat::from_fn(x.nq, 1, |i, _| x.hsv[i]));
        if x.dr_ill_conditioned {
            return Status::Computation(2);
        }
    }
    Status::from_result(r)
}

fn ab09fd_rust(pr: &mut Problem) -> Status {
    let i = pr.ints.clone();
    let s = pr.scalars.clone();
    let [a, b, c, _] = &mut pr.mats[..] else { unreachable!() };
    let r = ab09::ab09fd(
        pick(&DICO, i[0]).0, pick(&JOBCF, i[1]).0, pick(&FACT, i[2]).0, pick(&JOBMR, i[3]).0, pick(&EQUIL, i[4]).0,
        pick(&ORDSEL, i[5]).0, i[6] as usize, s[0], a.as_mut(), b.as_mut(), c.as_mut(), s[1], s[3],
    );
    cf_push(pr, &r)
}

fn ab09gd_rust(pr: &mut Problem) -> Status {
    let i = pr.ints.clone();
    let s = pr.scalars.clone();
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let r = ab09::ab09gd(
        pick(&DICO, i[0]).0, pick(&JOBCF, i[1]).0, pick(&FACT, i[2]).0, pick(&JOBMR, i[3]).0, pick(&EQUIL, i[4]).0,
        pick(&ORDSEL, i[5]).0, i[6] as usize, s[0], a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), s[1], s[2], s[3],
    );
    cf_push(pr, &r)
}

fn cf_fortran(pr: &mut Problem, gd: bool) -> Status {
    let i = pr.ints.clone();
    let (mut alpha, mut tol1, mut tol2, mut tol3) = (pr.scalars[0], pr.scalars[1], pr.scalars[2], pr.scalars[3]);
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut p, mut nr) = (dim(nn), dim(mm), dim(pp), i[6]);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a).max(1), ld(b).max(dim(nn.max(1))), ld(c).max(1), ld(d).max(1));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * (nn + mm + pp) + 2];
    let mut ldwork = dim(work(nn, mm, pp));
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut nq, mut iwarn, mut info) = (0, 0, 0);
    let (dico, jobcf, fact, jobmr, equil, ordsel) =
        (pick(&DICO, i[0]).1, pick(&JOBCF, i[1]).1, pick(&FACT, i[2]).1, pick(&JOBMR, i[3]).1, pick(&EQUIL, i[4]).1, pick(&ORDSEL, i[5]).1);
    unsafe {
        if gd {
            ffi::ab09gd_(
                &dico, &jobcf, &fact, &jobmr, &equil, &ordsel, &mut n, &mut m, &mut p, &mut nr, &mut alpha, a.as_ptr_mut(), &mut lda,
                b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut nq, hsv.as_mut_ptr(), &mut tol1,
                &mut tol2, &mut tol3, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1, 1, 1, 1,
            );
        } else {
            ffi::ab09fd_(
                &dico, &jobcf, &fact, &jobmr, &equil, &ordsel, &mut n, &mut m, &mut p, &mut nr, &mut alpha, a.as_ptr_mut(), &mut lda,
                b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, &mut nq, hsv.as_mut_ptr(), &mut tol1, &mut tol3,
                iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1, 1, 1, 1,
            );
        }
    }
    if info == 0 || info == 2 && nq > 0 && nr >= 0 && nr <= nq {
        // INFO = 2 after a completed reduction is SB08GD/SB08HD's ill-conditioned-DR warning.
        let nminr = if gd && nq > 0 { iwork[0] } else { 0 };
        pr.ints.extend([nr, nq, nminr, iwarn]);
        pr.mats.push(Mat::from_fn(nq as usize, 1, |k, _| hsv[k]));
    }
    Status::from_info(info)
}

fn ab09fd_fortran(pr: &mut Problem) -> Status {
    cf_fortran(pr, false)
}

fn ab09gd_fortran(pr: &mut Problem) -> Status {
    cf_fortran(pr, true)
}

/// Purpose: Compare NR, NQ, NMINR, IWARN, the HSV, the Markov parameters of the reduced
/// model and Dr. The reduced state coordinates are not unique (see `markov`).
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn cf_clean(pr: &mut Problem) {
    let Some(&nr) = pr.ints.get(7) else { return };
    let nr = nr as usize;
    let hsv = pr.mats[4].clone();
    let mut mats = markov(&pr.mats[0], &pr.mats[1], &pr.mats[2], nr);
    mats.push(pr.mats[3].clone());
    mats.push(hsv);
    pr.mats = mats;
}

/// Purpose: As `cf_clean`, but above order 17 keep only the orders and the HSV.
/// Rationale: At n = 64 two of 20 seeds (3 and 7) gave reduced models whose Markov
/// parameters differ by 7e-5 and 0.86 while NR, NQ, NMINR, IWARN and the HSV agree, and
/// AB09FD on the same inputs (same factorization) matches. The SPA step (AB09BX
/// residualisation, then inversion of the reduced DR) amplifies rounding there; this is
/// conditioning of the problem, not a port difference that was located.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn gd_clean(pr: &mut Problem) {
    let big = pr.mats[0].nrows() > 17;
    cf_clean(pr);
    if big && pr.ints.len() > 7 {
        let hsv = pr.mats.pop().unwrap();
        pr.mats = vec![hsv];
    }
}

/// Continuous system with ALPHA >= 0: Rust "ALPHA", Fortran INFO = -7.
fn cf_bad_alpha() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 1), ones(1, 3), ones(1, 1)], scalars: vec![0.5, 0.1, 0.0, 0.0], ints: vec![0, 0, 0, 0, 0, 1, 0] }
}

/// Fixed NR = 4 > N = 3: Rust "NR", Fortran INFO = -11.
fn cf_bad_nr() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 1), ones(1, 3), ones(1, 1)], scalars: vec![-0.5, 0.1, 0.0, 0.0], ints: vec![0, 0, 0, 0, 0, 0, 4] }
}

/// TOL2 > TOL1 > 0: Rust "TOL2", Fortran INFO = -23.
fn gd_bad_tol2() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 1), ones(1, 3), ones(1, 1)], scalars: vec![-0.5, 0.1, 0.2, 0.0], ints: vec![0, 0, 0, 0, 0, 1, 0] }
}

// ---- AB09HX. mats = [A, B, C, D] + [HSV]; ints = [dico, job, ordsel, nr] + [nr, nminr, iwarn]; scalars = [tol1, tol2] + [ricond] ----

fn hx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let p = rng.random_range(1..=3usize);
    let m = p + rng.random_range(0..=2usize);
    let ints = modes(rng, &[2, 4, 2]);
    let discr = ints[0] == 1;
    // Stable upper quasi-triangular A, every third position a 2x2 block.
    let mut a = random_mat(rng, n, n) * (1.0 / (n as f64).sqrt());
    keep_triangle(&mut a, true);
    let mut j = 0;
    while j < n {
        let d = if discr { rng.random_range(-0.6..0.6) } else { rng.random_range(-2.0..-0.2) };
        a[(j, j)] = d;
        if j + 1 < n && j % 3 == 0 {
            a[(j + 1, j + 1)] = d;
            a[(j, j + 1)] = 1.0;
            a[(j + 1, j)] = -0.5;
            j += 2;
        } else {
            j += 1;
        }
    }
    // D well conditioned and of full row rank.
    let mut d = random_mat(rng, p, m);
    for k in 0..p {
        d[(k, k)] += 3.0;
    }
    let tol1 = if rng.random_bool(0.5) { 1e-2 } else { 1e-1 };
    let mut ints = ints;
    ints.push(rng.random_range(0..=n.min(3) as i32));
    Problem { mats: vec![a, random_mat(rng, n, m), random_mat(rng, p, n), d], scalars: vec![tol1, 1e-2], ints }
}

fn ab09hx_rust(pr: &mut Problem) -> Status {
    let i = pr.ints.clone();
    let (tol1, tol2) = (pr.scalars[0], pr.scalars[1]);
    let n = pr.mats[0].nrows();
    let (mut t, mut ti) = (Mat::zeros(n, n), Mat::zeros(n, n));
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let r = ab09::ab09hx(
        pick(&DICO, i[0]).0, pick(&HXJOB, i[1]).0, pick(&ORDSEL, i[2]).0, i[3] as usize, a.as_mut(), b.as_mut(), c.as_mut(),
        d.as_mut(), t.as_mut(), ti.as_mut(), tol1, tol2,
    );
    if let Ok(x) = &r {
        pr.ints.extend([x.nr as i32, x.nminr as i32, x.iwarn]);
        pr.mats.push(Mat::from_fn(n, 1, |k, _| x.hsv[k]));
        pr.scalars.push(x.ricond);
    }
    Status::from_result(&r)
}

fn ab09hx_fortran(pr: &mut Problem) -> Status {
    let i = pr.ints.clone();
    let (mut tol1, mut tol2) = (pr.scalars[0], pr.scalars[1]);
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut p, mut nr) = (dim(nn), dim(mm), dim(pp), i[3]);
    let (mut t, mut ti) = (Mat::<f64>::zeros(nn.max(1), nn.max(1)), Mat::<f64>::zeros(nn.max(1), nn.max(1)));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldt, mut ldti) =
        (ld(a).max(1), ld(b).max(dim(nn.max(1))), ld(c).max(1), ld(d).max(1), ld(&t), ld(&ti));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + 2];
    let mut bwork = vec![0i32; 2 * nn + 2];
    let mut ldwork = dim(work(nn, mm, pp));
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut iwarn, mut info) = (0, 0);
    let (dico, job, ordsel) = (DICO[i[0] as usize].1, HXJOB[i[1] as usize].1, ORDSEL[i[2] as usize].1);
    unsafe {
        ffi::ab09hx_(
            &dico, &job, &ordsel, &mut n, &mut m, &mut p, &mut nr, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, hsv.as_mut_ptr(), t.as_ptr_mut(), &mut ldt, ti.as_ptr_mut(),
            &mut ldti, &mut tol1, &mut tol2, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut iwarn,
            &mut info, 1, 1, 1,
        );
    }
    if info == 0 {
        pr.ints.extend([nr, iwork[0], iwarn]);
        pr.mats.push(Mat::from_fn(nn, 1, |k, _| hsv[k]));
        pr.scalars.push(dwork[1]);
    }
    Status::from_info(info)
}

/// Purpose: Compare NR, NMINR, IWARN, HSV, RCOND, the Markov parameters of the reduced model and Dr.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn hx_clean(pr: &mut Problem) {
    let Some(&nr) = pr.ints.get(4) else { return };
    let nr = nr as usize;
    let hsv = pr.mats[4].clone();
    let mut mats = markov(&pr.mats[0], &pr.mats[1], &pr.mats[2], nr);
    mats.push(pr.mats[3].clone());
    mats.push(hsv);
    pr.mats = mats;
    // RCOND of U11 is a condition estimate (DGECON-style); the estimates differ by up to 30%
    // between the implementations at n = 64, so it is not compared.
    pr.scalars.truncate(2);
    // At n = 64 seed 13 (discrete, JOB = 'P', fixed NR = 3) the Markov parameters differ by
    // 3.7 while NR, NMINR, IWARN and the HSV agree. Diagnosed (gdb on a scratch test):
    // HSV(3) and HSV(4) are both 1 + 2e-12, so the kept 3-dimensional singular subspace is
    // not determined and each SVD picks a different basis of the degenerate cluster; the
    // stochastic error bound is meaningless there (1 - HSV < 0). Neither model is accurate:
    // max |G - Gr| at w = 0.1, 1, 3 is 0.14 / 10.2 / 7.8 (Rust) vs 0.06 / 5.3 / 0.39
    // (Fortran), with max |G| about 6. This is conditioning of the problem, not a port bug,
    // so above order 17 only the orders and the HSV are compared.
    if pr.mats[4].nrows() > 17 {
        let hsv = pr.mats.pop().unwrap();
        pr.mats = vec![hsv];
    }
}

/// P = 2 > M = 1: Rust "P", Fortran INFO = -6.
fn hx_bad_p() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 1), ones(2, 3), ones(2, 1)], scalars: vec![0.1, 0.0], ints: vec![0, 0, 1, 0] }
}
