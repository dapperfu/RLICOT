//! Comparison cases for port group p27 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::{ab09, ab13};

/// Sizes for the O(n^3) Schur/SVD-based reducers.
const RED_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "ab09md", sizes: RED_SIZES, illegal: &[ab09md_bad_alpha as fn() -> Problem, ab09md_bad_nr], make: red_make, rust: ab09md_rust, fortran: ab09md_fortran, clean: red_clean, tol_k: 256.0, ..Case::DEFAULT },
    Case { name: "ab09nd", sizes: RED_SIZES, illegal: &[ab09nd_bad_tol2 as fn() -> Problem, ab09nd_bad_alpha], make: red_make, rust: ab09nd_rust, fortran: ab09nd_fortran, clean: red_clean, tol_k: 256.0, ..Case::DEFAULT },
    Case { name: "ab13ad", sizes: RED_SIZES, illegal: &[ab13ad_bad_alpha as fn() -> Problem], make: ab13ad_make, rust: ab13ad_rust, fortran: ab13ad_fortran, clean: ab13ad_clean, tol_k: 256.0, ..Case::DEFAULT },
];

const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const JOB: [(ab09::Ab09axJob, u8); 2] = [(ab09::Ab09axJob::Balanced, b'B'), (ab09::Ab09axJob::BalancingFree, b'N')];
const ORDSEL: [(ab09::OrdSel, u8); 2] = [(ab09::OrdSel::Fixed, b'F'), (ab09::OrdSel::Auto, b'A')];
const EQUIL: [(bool, u8); 2] = [(false, b'N'), (true, b'S')];

fn lead(a: &Mat<f64>, r: usize, c: usize) -> Mat<f64> {
    a.as_ref().submatrix(0, 0, r, c).to_owned()
}

/// A = H * S * H with H a random Householder reflector and S upper quasi-triangular with a
/// mix of ALPHA-stable and ALPHA-unstable eigenvalues kept well away from the ALPHA boundary
/// (the stable/unstable split, and so NU, must not depend on rounding).
fn split_matrix(rng: &mut SmallRng, n: usize, discr: bool) -> Mat<f64> {
    // Off-diagonal part scaled by 1/sqrt(n) to keep the Sylvester separation well conditioned.
    let mut s = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    keep_triangle(&mut s, true);
    let mut j = 0;
    while j < n {
        let unstable = rng.random_bool(0.3);
        let d = match (discr, unstable) {
            (false, false) => rng.random_range(-2.0..-0.3),
            (false, true) => rng.random_range(0.2..1.5),
            (true, false) => rng.random_range(-0.6..0.6),
            (true, true) => rng.random_range(1.2..2.0) * if rng.random_bool(0.5) { 1.0 } else { -1.0 },
        };
        if j + 1 < n && j % 3 == 0 {
            s[(j, j)] = d;
            s[(j + 1, j + 1)] = d;
            s[(j, j + 1)] = 0.5;
            s[(j + 1, j)] = -0.5;
            j += 2;
        } else {
            s[(j, j)] = d;
            j += 1;
        }
    }
    let v = random_mat(rng, n, 1);
    let vv = (v.transpose() * &v)[(0, 0)].max(f64::MIN_POSITIVE);
    let h = Mat::<f64>::identity(n, n) - (&v * v.transpose()) * (2.0 / vv);
    &h * &s * &h
}

/// mats = [A, B, C, D]; ints = [dico, job, equil, ordsel, nr]; scalars = [alpha, tol1, tol2].
fn red_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let [dico, job, equil, ordsel] = modes(rng, &[2, 2, 2, 2])[..] else { unreachable!() };
    let a = split_matrix(rng, n, dico == 1);
    let alpha = match (dico, rng.random_bool(0.5)) {
        (0, true) => 0.0,
        (0, false) => -0.1,
        (_, true) => 1.0,
        (_, false) => 0.9,
    };
    // Thresholds well above the n*eps*HSV(1) floor (see p17: kept states are scaled by 1/sqrt(HSV)).
    let tol1 = if rng.random_bool(0.5) { 1e-2 } else { 1e-1 };
    let tol2 = if rng.random_bool(0.5) { 1e-4 } else { 1e-3 };
    Problem {
        mats: vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m)],
        scalars: vec![alpha, tol1, tol2],
        ints: vec![dico, job, equil, ordsel, rng.random_range(0..=n.min(8) as i32)],
    }
}

/// Markov parameters C*B, C*A*B, C*A^2*B: invariant under any state similarity.
fn markov(a: &Mat<f64>, b: &Mat<f64>, c: &Mat<f64>) -> Vec<Mat<f64>> {
    let ab: Mat<f64> = a * b;
    let aab: Mat<f64> = a * &ab;
    vec![c * b, c * &ab, c * &aab]
}

/// Outputs appended: ints += [nr, ns, iwarn] (+ nminr for AB09ND); mats += [HSV (n x 1)].
/// Only the leading NR parts of A, B, C are defined. Their state basis is not comparable:
/// the 2x2 blocks of the real Schur form from DGEES (via TB01KD) come out with opposite
/// off-diagonal signs in the Rust LAPACK port and the reference LAPACK (also seen in the
/// TAB09MD example; both realizations have the same transfer function, checked to 1e-15),
/// and the B&T states carry SVD sign freedom. As for TB01KD in p15, compare the similarity
/// invariants (Markov parameters of the reduced model) instead of Ar, Br, Cr.
fn red_clean(p: &mut Problem) {
    let nr = p.ints[5] as usize;
    let (m, pp) = (p.mats[1].ncols(), p.mats[2].nrows());
    let ar = lead(&p.mats[0], nr, nr);
    let br = lead(&p.mats[1], nr, m);
    let cr = lead(&p.mats[2], pp, nr);
    let mut out = markov(&ar, &br, &cr);
    out.push(p.mats[3].clone());
    out.push(p.mats[4].clone());
    p.mats = out;
}

/// AB13AD: A, B, C are the TB01KD-transformed system (Schur basis not comparable, see
/// red_clean); keep the Markov parameters of the leading NS stable block and the HSV.
fn ab13ad_clean(p: &mut Problem) {
    let ns = p.ints[2] as usize;
    let (m, pp) = (p.mats[1].ncols(), p.mats[2].nrows());
    let mut out = markov(&lead(&p.mats[0], ns, ns), &lead(&p.mats[1], ns, m), &lead(&p.mats[2], pp, ns));
    out.push(p.mats[3].clone());
    p.mats = out;
}

fn hsv_col(n: usize, h: &[f64]) -> Mat<f64> {
    Mat::from_fn(n, 1, |i, _| h.get(i).copied().unwrap_or(0.0))
}

fn ldwork(nn: usize, mm: usize, pp: usize) -> i32 {
    let s = nn.max(mm).max(pp);
    dim((nn * (2 * nn + s + 5) + nn * (nn + 1) / 2).max(1) + 8 * nn * nn + 64 * (nn + 1))
}

// ---- AB09MD: B&T of the ALPHA-stable part. ----

fn ab09md_rust(p: &mut Problem) -> Status {
    let [dico, job, equil, ordsel, nr] = p.ints[..5] else { unreachable!() };
    let n = p.mats[0].nrows();
    let [a, b, c, _d] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09md(
        pick(&DICO, dico).0, pick(&JOB, job).0, pick(&EQUIL, equil).0, pick(&ORDSEL, ordsel).0, nr as usize, p.scalars[0],
        a.as_mut(), b.as_mut(), c.as_mut(), p.scalars[1],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.ns as i32, x.iwarn]);
        p.mats.push(hsv_col(n, &x.hsv));
    }
    Status::from_result(&r)
}

fn ab09md_fortran(p: &mut Problem) -> Status {
    let [dico, job, equil, ordsel, mut nr] = p.ints[..5] else { unreachable!() };
    let (dico, job, equil, ordsel) = (pick(&DICO, dico).1, pick(&JOB, job).1, pick(&EQUIL, equil).1, pick(&ORDSEL, ordsel).1);
    let (mut alpha, mut tol) = (p.scalars[0], p.scalars[1]);
    let nn = p.mats[0].nrows();
    let [a, b, c, _d] = &mut p.mats[..] else { unreachable!() };
    let (mm, pp) = (b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut ns, mut iwarn, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0, 0);
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(b).max(dim(nn.max(1))), ld(c));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + 2];
    let mut lw = ldwork(nn, mm, pp);
    let mut dwork = vec![0.0; lw as usize];
    unsafe {
        ffi::ab09md_(
            &dico, &job, &equil, &ordsel, &mut n, &mut m, &mut p_, &mut nr, &mut alpha, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(),
            &mut ldb, c.as_ptr_mut(), &mut ldc, &mut ns, hsv.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(),
            &mut lw, &mut iwarn, &mut info, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        // NS is not set by the Fortran quick return (MIN(N,M,P) = 0); the port reports 0.
        if nn.min(mm).min(pp) == 0 {
            ns = 0;
        }
        p.ints.extend([nr, ns, iwarn]);
        p.mats.push(hsv_col(nn, &hsv[..ns as usize]));
    }
    Status::from_info(info)
}

/// ALPHA = 0.5 > 0 for a continuous system: Rust "ALPHA", Fortran INFO = -9.
fn ab09md_bad_alpha() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.5, 0.1, 0.0], ints: vec![0, 0, 0, 1, 0] }
}

/// Fixed NR = 4 > N = 3: Rust "NR", Fortran INFO = -8.
fn ab09md_bad_nr() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.0, 0.1, 0.0], ints: vec![0, 0, 0, 0, 4] }
}

// ---- AB09ND: SPA of the ALPHA-stable part. ----

fn ab09nd_rust(p: &mut Problem) -> Status {
    let [dico, job, equil, ordsel, nr] = p.ints[..5] else { unreachable!() };
    let n = p.mats[0].nrows();
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09nd(
        pick(&DICO, dico).0, pick(&JOB, job).0, pick(&EQUIL, equil).0, pick(&ORDSEL, ordsel).0, nr as usize, p.scalars[0],
        a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), p.scalars[1], p.scalars[2],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.ns as i32, x.iwarn, x.nminr as i32]);
        p.mats.push(hsv_col(n, &x.hsv));
    }
    Status::from_result(&r)
}

fn ab09nd_fortran(p: &mut Problem) -> Status {
    let [dico, job, equil, ordsel, mut nr] = p.ints[..5] else { unreachable!() };
    let (dico, job, equil, ordsel) = (pick(&DICO, dico).1, pick(&JOB, job).1, pick(&EQUIL, equil).1, pick(&ORDSEL, ordsel).1);
    let (mut alpha, mut tol1, mut tol2) = (p.scalars[0], p.scalars[1], p.scalars[2]);
    let nn = p.mats[0].nrows();
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mm, pp) = (b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut ns, mut iwarn, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b).max(dim(nn.max(1))), ld(c), ld(d));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + 2];
    let mut lw = ldwork(nn, mm, pp);
    let mut dwork = vec![0.0; lw as usize];
    unsafe {
        ffi::ab09nd_(
            &dico, &job, &equil, &ordsel, &mut n, &mut m, &mut p_, &mut nr, &mut alpha, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(),
            &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut ns, hsv.as_mut_ptr(), &mut tol1, &mut tol2,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut lw, &mut iwarn, &mut info, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        if nn.min(mm).min(pp) == 0 {
            ns = 0;
        }
        p.ints.extend([nr, ns, iwarn, iwork[0]]);
        p.mats.push(hsv_col(nn, &hsv[..ns as usize]));
    }
    Status::from_info(info)
}

/// TOL2 = 0.2 > TOL1 = 0.1: Rust "TOL2", Fortran INFO = -21.
fn ab09nd_bad_tol2() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.0, 0.1, 0.2], ints: vec![0, 0, 0, 1, 0] }
}

/// ALPHA = 1.5 > 1 for a discrete system: Rust "ALPHA", Fortran INFO = -9.
fn ab09nd_bad_alpha() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![1.5, 0.1, 0.0], ints: vec![1, 0, 0, 1, 0] }
}

// ---- AB13AD: Hankel-norm of the ALPHA-stable projection. mats = [A, B, C] + [HSV]; ints = [dico, equil] + [ns]; scalars = [alpha] + [norm] ----

fn ab13ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut p = red_make(n, rng);
    p.mats.truncate(3);
    p.scalars.truncate(1);
    p.ints = vec![p.ints[0], p.ints[2]];
    p
}

fn ab13ad_rust(p: &mut Problem) -> Status {
    let [dico, equil] = p.ints[..2] else { unreachable!() };
    let n = p.mats[0].nrows();
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let r = ab13::ab13ad(pick(&DICO, dico).0, pick(&EQUIL, equil).0, p.scalars[0], a.as_mut(), b.as_mut(), c.as_mut());
    if let Ok(x) = &r {
        p.ints.push(x.ns as i32);
        p.scalars.push(x.norm);
        p.mats.push(hsv_col(n, &x.hsv));
    }
    Status::from_result(&r)
}

fn ab13ad_fortran(p: &mut Problem) -> Status {
    let [dico, equil] = p.ints[..2] else { unreachable!() };
    let (dico, equil) = (pick(&DICO, dico).1, pick(&EQUIL, equil).1);
    let mut alpha = p.scalars[0];
    let nn = p.mats[0].nrows();
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let (mm, pp) = (b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut ns, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0);
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(b).max(dim(nn.max(1))), ld(c));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut lw = ldwork(nn, mm, pp);
    let mut dwork = vec![0.0; lw as usize];
    let norm = unsafe {
        ffi::ab13ad_(
            &dico, &equil, &mut n, &mut m, &mut p_, &mut alpha, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, &mut ns, hsv.as_mut_ptr(), dwork.as_mut_ptr(), &mut lw, &mut info, 1, 1,
        )
    };
    if info == 0 {
        p.ints.push(ns);
        p.scalars.push(norm);
        p.mats.push(hsv_col(nn, &hsv[..ns as usize]));
    }
    Status::from_info(info)
}

/// ALPHA = 1.5 > 1 for a discrete system: Rust "ALPHA", Fortran INFO = -6.
fn ab13ad_bad_alpha() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3)], scalars: vec![1.5], ints: vec![1, 0] }
}
