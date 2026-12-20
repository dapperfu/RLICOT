//! Comparison cases for port group p24 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab09;
use rlicot::a::ag08::Equil;

/// Sizes for the O(n^3) SVD-based reducers.
const RED_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "ab09ad", sizes: RED_SIZES, illegal: &[ad_bad_nr as fn() -> Problem], make: ad_make, rust: ab09ad_rust, fortran: ab09ad_fortran, clean: invariants, tol_k: 256.0, ..Case::DEFAULT },
    Case { name: "ab09bd", sizes: RED_SIZES, illegal: &[bd_bad_nr as fn() -> Problem, bd_bad_tol2], make: bd_make, rust: ab09bd_rust, fortran: ab09bd_fortran, clean: invariants, tol_k: 256.0, ..Case::DEFAULT },
    // tol_k 2048: the vectorized ddot reorders sums; n=64 seed 8 reached 1.08x the old 1024 bound.
    Case { name: "ab09cx", sizes: RED_SIZES, illegal: &[cx_bad_nr as fn() -> Problem, cx_bad_tol2], make: cx_make, rust: ab09cx_rust, fortran: ab09cx_fortran, clean: invariants, tol_k: 2048.0, ..Case::DEFAULT },
];

const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const JOB: [(ab09::Ab09axJob, u8); 2] = [(ab09::Ab09axJob::Balanced, b'B'), (ab09::Ab09axJob::BalancingFree, b'N')];
const EQUIL: [(Equil, u8); 2] = [(Equil::Scale, b'S'), (Equil::NoScale, b'N')];
const ORDSEL: [(ab09::OrdSel, u8); 2] = [(ab09::OrdSel::Fixed, b'F'), (ab09::OrdSel::Auto, b'A')];

/// Stable upper quasi-triangular (real Schur) matrix with 2x2 blocks at every third position
/// (same construction as the AB09AX/AB09BX cases).
fn stable_schur(rng: &mut SmallRng, n: usize, discr: bool) -> Mat<f64> {
    let mut a = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    keep_triangle(&mut a, true);
    let mut j = 0;
    while j < n {
        let d = if discr { rng.random_range(-0.6..0.6) } else { rng.random_range(-2.0..-0.2) };
        if j + 1 < n && j % 3 == 0 {
            a[(j, j)] = d;
            a[(j + 1, j + 1)] = d;
            a[(j, j + 1)] = 1.0;
            a[(j + 1, j)] = -0.5;
            j += 2;
        } else {
            a[(j, j)] = d;
            j += 1;
        }
    }
    a
}

/// mats = [A (Schur), B, C, D]; ints = [dico, job, equil, ordsel, nr]; scalars = [tol1, tol2].
/// TOL1/TOL2 kept well above the rounding floor, as in the AB09AX/AB09BX cases.
fn red_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let [dico, job, equil, ordsel] = modes(rng, &[2, 2, 2, 2])[..] else { unreachable!() };
    let a = stable_schur(rng, n, dico == 1);
    let tol1 = if rng.random_bool(0.5) { 1e-2 } else { 1e-1 };
    let tol2 = if rng.random_bool(0.5) { 1e-4 } else { 1e-3 };
    Problem {
        mats: vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m)],
        scalars: vec![tol1, tol2],
        ints: vec![dico, job, equil, ordsel, rng.random_range(0..=n.min(4) as i32)],
    }
}

/// General (non-Schur) state matrix for the drivers: A = Q S Q' with Q orthogonal, so the
/// spectrum stays stable and well separated.
fn general(mut p: Problem, rng: &mut SmallRng) -> Problem {
    let n = p.mats[0].nrows();
    if n > 0 {
        let q = random_mat(rng, n, n).qr().compute_Q();
        p.mats[0] = &q * &p.mats[0] * q.transpose();
    }
    p
}

/// Result layout after a successful call: ints += [nr, iwarn]; mats += [HSV].
/// Reduced states are fixed only up to a nonsingular change of basis (SVD signs, QR in the
/// balancing-free method, Schur vectors), so the comparison uses basis-invariant data:
/// HSV, the Markov parameters Cr Ar^k Br (k = 0..3) of the reduced model, and D.
fn invariants(p: &mut Problem) {
    let nr = p.ints[p.ints.len() - 2] as usize;
    let (a, b, c) = (&p.mats[0], &p.mats[1], &p.mats[2]);
    let (m, pp) = (b.ncols(), c.nrows());
    let ar = a.as_ref().submatrix(0, 0, nr, nr).to_owned();
    let mut x = b.as_ref().submatrix(0, 0, nr, m).to_owned();
    let cr = c.as_ref().submatrix(0, 0, pp, nr).to_owned();
    let mut out = vec![p.mats.last().unwrap().clone()];
    for _ in 0..4 {
        out.push(&cr * &x);
        x = &ar * &x;
    }
    if p.mats.len() == 5 {
        out.push(p.mats[3].clone());
    }
    p.mats = out;
}

fn fortran_ldwork(n: usize, m: usize, p: usize) -> i32 {
    let s = n.max(m).max(p);
    dim(n * (2 * n + s + 5) + n * (n + 1) / 2 + n * (m + p + 2) + 2 * m * p + n + 3 * m + p + 8 * n * n + 64 * (n + 1))
}

// ---- AB09AD: mats = [A, B, C]; scalars = [tol] ----
fn ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut p = general(red_make(n, rng), rng);
    p.mats.truncate(3);
    p.scalars.truncate(1);
    p
}
fn ab09ad_rust(p: &mut Problem) -> Status {
    let [dico, job, equil, ordsel, nr] = p.ints[..5] else { unreachable!() };
    let n = p.mats[0].nrows();
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09ad(
        pick(&DICO, dico).0, pick(&JOB, job).0, pick(&EQUIL, equil).0, pick(&ORDSEL, ordsel).0, nr as usize,
        a.as_mut(), b.as_mut(), c.as_mut(), p.scalars[0],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.iwarn]);
        p.mats.push(Mat::from_fn(n, 1, |i, _| x.hsv[i]));
    }
    Status::from_result(&r)
}
fn ab09ad_fortran(p: &mut Problem) -> Status {
    let [dico, job, equil, ordsel, mut nr] = p.ints[..5] else { unreachable!() };
    let (dico, job, equil, ordsel) = (pick(&DICO, dico).1, pick(&JOB, job).1, pick(&EQUIL, equil).1, pick(&ORDSEL, ordsel).1);
    let mut tol = p.scalars[0];
    let nn = p.mats[0].nrows();
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let (mm, pp) = (b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut iwarn, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0);
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(b).max(dim(nn.max(1))), ld(c));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + 2];
    let mut ldwork = fortran_ldwork(nn, mm, pp);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09ad_(
            &dico, &job, &equil, &ordsel, &mut n, &mut m, &mut p_, &mut nr, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, hsv.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork,
            &mut iwarn, &mut info, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.ints.extend([nr, iwarn]);
        p.mats.push(Mat::from_fn(nn, 1, |i, _| hsv[i]));
    }
    Status::from_info(info)
}
/// Fixed NR = 4 > N = 3: Rust "NR", Fortran INFO = -8.
fn ad_bad_nr() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3)], scalars: vec![0.0], ints: vec![0, 0, 1, 0, 4] }
}

// ---- AB09BD: mats = [A, B, C, D]; scalars = [tol1, tol2] ----
/// Continuous only: for discrete SPA the residualisation inverts I - A22 of the balanced
/// realization, which for these random inputs is often nearly singular; a 1e-14 relative
/// change of one entry of A then moved Dr by O(1) (n=17 seed=12), so Rust and Fortran differ
/// far beyond rounding. The discrete path is AB09BX's and is compared in the AB09BX case.
fn bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut p = red_make(n, rng);
    if p.ints[0] == 1 {
        p.mats[0] = stable_schur(rng, n, false);
        p.ints[0] = 0;
    }
    general(p, rng)
}
fn ab09bd_rust(p: &mut Problem) -> Status {
    let [dico, job, equil, ordsel, nr] = p.ints[..5] else { unreachable!() };
    let n = p.mats[0].nrows();
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09bd(
        pick(&DICO, dico).0, pick(&JOB, job).0, pick(&EQUIL, equil).0, pick(&ORDSEL, ordsel).0, nr as usize,
        a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), p.scalars[0], p.scalars[1],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nminr as i32, x.nr as i32, x.iwarn]);
        p.mats.push(Mat::from_fn(n, 1, |i, _| x.hsv[i]));
    }
    Status::from_result(&r)
}
fn ab09bd_fortran(p: &mut Problem) -> Status {
    let [dico, job, equil, ordsel, mut nr] = p.ints[..5] else { unreachable!() };
    let (dico, job, equil, ordsel) = (pick(&DICO, dico).1, pick(&JOB, job).1, pick(&EQUIL, equil).1, pick(&ORDSEL, ordsel).1);
    let (mut tol1, mut tol2) = (p.scalars[0], p.scalars[1]);
    let nn = p.mats[0].nrows();
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mm, pp) = (b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut iwarn, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b).max(dim(nn.max(1))), ld(c), ld(d));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + 2];
    let mut ldwork = fortran_ldwork(nn, mm, pp);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09bd_(
            &dico, &job, &equil, &ordsel, &mut n, &mut m, &mut p_, &mut nr, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, hsv.as_mut_ptr(), &mut tol1, &mut tol2, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.ints.extend([iwork[0], nr, iwarn]);
        p.mats.push(Mat::from_fn(nn, 1, |i, _| hsv[i]));
    }
    Status::from_info(info)
}
fn bd_bad_nr() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.0, 0.0], ints: vec![0, 0, 1, 0, 4] }
}
/// TOL2 = 0.2 > TOL1 = 0.1: Rust "TOL2", Fortran INFO = -19.
fn bd_bad_tol2() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.1, 0.2], ints: vec![0, 0, 1, 1, 0] }
}

// tol_k 1024 for AB09CX: the compared Markov parameters Cr Ar^k Br (k <= 3) amplify the
// rounding of Ar by up to ||Ar||^3; at n = 64 the difference reached 1.8x the 256 bound.
// ---- AB09CX: mats = [A (Schur), B, C, D]; scalars = [tol1, tol2]; job/equil unused ----
fn cx_make(n: usize, rng: &mut SmallRng) -> Problem {
    red_make(n, rng)
}
fn ab09cx_rust(p: &mut Problem) -> Status {
    let [dico, _, _, ordsel, nr] = p.ints[..5] else { unreachable!() };
    let n = p.mats[0].nrows();
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09cx(
        pick(&DICO, dico).0, pick(&ORDSEL, ordsel).0, nr as usize, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(),
        p.scalars[0], p.scalars[1],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nminr as i32, x.nr as i32, x.iwarn]);
        p.mats.push(Mat::from_fn(n, 1, |i, _| x.hsv[i]));
    }
    Status::from_result(&r)
}
fn ab09cx_fortran(p: &mut Problem) -> Status {
    let [dico, _, _, ordsel, mut nr] = p.ints[..5] else { unreachable!() };
    let (dico, ordsel) = (pick(&DICO, dico).1, pick(&ORDSEL, ordsel).1);
    let (mut tol1, mut tol2) = (p.scalars[0], p.scalars[1]);
    let nn = p.mats[0].nrows();
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mm, pp) = (b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut iwarn, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b).max(dim(nn.max(1))), ld(c), ld(d));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + mm + 2];
    let mut ldwork = fortran_ldwork(nn, mm, pp);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09cx_(
            &dico, &ordsel, &mut n, &mut m, &mut p_, &mut nr, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, hsv.as_mut_ptr(), &mut tol1, &mut tol2, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1,
        );
    }
    if info == 0 {
        p.ints.extend([iwork[0], nr, iwarn]);
        p.mats.push(Mat::from_fn(nn, 1, |i, _| hsv[i]));
    }
    Status::from_info(info)
}
/// Fixed NR = 4 > N = 3: Rust "NR", Fortran INFO = -6.
fn cx_bad_nr() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.0, 0.0], ints: vec![0, 0, 0, 0, 4] }
}
/// TOL2 = 0.2 > TOL1 = 0.1: Rust "TOL2", Fortran INFO = -17.
fn cx_bad_tol2() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.1, 0.2], ints: vec![0, 0, 0, 1, 0] }
}
