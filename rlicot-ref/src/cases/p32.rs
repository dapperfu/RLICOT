//! Comparison cases for port group p32 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab09;
use rlicot::a::ag08::Equil;

/// Sizes for the O(n^3) Schur/SVD-based reducers.
const RED_SIZES: &[usize] = &[4, 16, 64, 128];

// tol_k = 256 as for the sibling reducers in p24/p27: the outputs pass through Schur, two
// Lyapunov solves, SVD, DGELSX and a second Schur separation, and the vectorized la kernels
// sum in a different order from reference BLAS, so agreement is a few hundred n*eps.
// AB09CD gets 2048. The overshoots are conditioning, not a port difference: at n = 64, seed 54
// (Auto, NR = 47) C*Ar^2*B differed by 3.7e-10 (2.6x the 512 bound, relative 1.9e-11) while
// HSV agreed to 1.2e-13, NR/NMINR/IWARN matched, and CB, CAB agreed to 2e-13/3e-12 relative.
// HSV(47) = 9.137e-3 and HSV(48) = 9.062e-3 tie to 0.8% at the cut, so the all-pass dilation
// divides by sigma_i^2 - sigma_(NR+1)^2 ~ 1.4e-6, and |Ar| ~ 76 amplifies the second Markov
// parameter. With src/la/simd.rs dot made a plain sequential sum the diff was unchanged
// (3.71e-10), so it is not the SIMD reordering. Both reduced models have the same H-inf
// error vs the full system on a 400-point frequency grid (5.3255878e-3, <= HSV(NR+1)) and
// differ from each other by 2.1e-11 (|G| ~ 9.1). Seed 10 (n = 64) overshot 256 by 1.4x the same way.
pub const CASES: &[Case] = &[
    Case { name: "ab09cd", sizes: RED_SIZES, illegal: &[cd_bad_nr as fn() -> Problem, cd_bad_tol2], make: cd_make, rust: ab09cd_rust, fortran: ab09cd_fortran, clean: red_clean, tol_k: 2048.0, ..Case::DEFAULT },
    Case { name: "ab09ed", sizes: RED_SIZES, illegal: &[ed_bad_alpha as fn() -> Problem, ed_bad_tol2], make: ed_make, rust: ab09ed_rust, fortran: ab09ed_fortran, clean: red_clean, tol_k: 256.0, ..Case::DEFAULT },
];

const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const ORDSEL: [(ab09::OrdSel, u8); 2] = [(ab09::OrdSel::Fixed, b'F'), (ab09::OrdSel::Auto, b'A')];
const EQUIL: [(bool, u8); 2] = [(false, b'N'), (true, b'S')];

fn lead(a: &Mat<f64>, r: usize, c: usize) -> Mat<f64> {
    a.as_ref().submatrix(0, 0, r, c).to_owned()
}

/// A = H * S * H with H a random Householder reflector and S upper quasi-triangular; a
/// fraction `p_unstable` of the eigenvalues is ALPHA-unstable, all kept well away from the
/// ALPHA boundary so the stable/unstable split cannot depend on rounding (as in p27).
fn split_matrix(rng: &mut SmallRng, n: usize, discr: bool, p_unstable: f64) -> Mat<f64> {
    let mut s = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    keep_triangle(&mut s, true);
    let mut j = 0;
    while j < n {
        let unstable = rng.random_bool(p_unstable);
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

/// mats = [A, B, C, D]; ints = [dico, equil, ordsel, nr]; scalars = [alpha, tol1, tol2].
fn red_make_with(n: usize, rng: &mut SmallRng, p_unstable: f64) -> Problem {
    let (m, p) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let [dico, equil, ordsel] = modes(rng, &[2, 2, 2])[..] else { unreachable!() };
    let a = split_matrix(rng, n, dico == 1, p_unstable);
    let alpha = match (dico, rng.random_bool(0.5)) {
        (0, true) => 0.0,
        (0, false) => -0.1,
        (_, true) => 1.0,
        (_, false) => 0.9,
    };
    // Thresholds well above the n*eps*HSV(1) floor (see p17).
    let tol1 = if rng.random_bool(0.5) { 1e-2 } else { 1e-1 };
    let tol2 = if rng.random_bool(0.5) { 1e-4 } else { 1e-3 };
    Problem {
        mats: vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m)],
        scalars: vec![alpha, tol1, tol2],
        ints: vec![dico, equil, ordsel, rng.random_range(0..=n.min(8) as i32)],
    }
}

/// AB09CD needs a stable A.
fn cd_make(n: usize, rng: &mut SmallRng) -> Problem {
    red_make_with(n, rng, 0.0)
}

fn ed_make(n: usize, rng: &mut SmallRng) -> Problem {
    red_make_with(n, rng, 0.3)
}

/// Markov parameters C*B, C*A*B, C*A^2*B: invariant under any state similarity.
fn markov(a: &Mat<f64>, b: &Mat<f64>, c: &Mat<f64>) -> Vec<Mat<f64>> {
    let ab: Mat<f64> = a * b;
    let aab: Mat<f64> = a * &ab;
    vec![c * b, c * &ab, c * &aab]
}

/// Outputs appended: ints += [nr, ns, iwarn, nminr]; mats += [HSV (n x 1)].
/// The reduced Ar, Br, Cr are in a Schur basis that is not comparable between the Rust DGEES
/// port and reference LAPACK (2x2 block rotations, state signs; see p27 red_clean), so
/// compare their Markov parameters plus Dr (basis independent) and the HSV.
fn red_clean(p: &mut Problem) {
    let nr = p.ints[4] as usize;
    let (m, pp) = (p.mats[1].ncols(), p.mats[2].nrows());
    let mut out = markov(&lead(&p.mats[0], nr, nr), &lead(&p.mats[1], nr, m), &lead(&p.mats[2], pp, nr));
    out.push(p.mats[3].clone());
    out.push(p.mats[4].clone());
    p.mats = out;
}

fn hsv_col(n: usize, h: &[f64]) -> Mat<f64> {
    Mat::from_fn(n, 1, |i, _| h.get(i).copied().unwrap_or(0.0))
}

fn ldwork(nn: usize, mm: usize, pp: usize) -> i32 {
    let s = nn.max(mm).max(pp);
    let l2 = nn * (mm + pp + 2) + 2 * mm * pp + nn.min(mm) + (3 * mm).max(nn.min(mm) + pp);
    dim((nn * (2 * nn + s + 5) + nn * (nn + 1) / 2).max(l2).max(1) + 8 * nn * nn + 64 * (nn + s + 1))
}

// ---- AB09CD: Hankel-norm approximation of a stable system. ----

fn ab09cd_rust(p: &mut Problem) -> Status {
    let [dico, equil, ordsel, nr] = p.ints[..4] else { unreachable!() };
    let n = p.mats[0].nrows();
    let eq = if pick(&EQUIL, equil).0 { Equil::Scale } else { Equil::NoScale };
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09cd(
        pick(&DICO, dico).0, eq, pick(&ORDSEL, ordsel).0, nr as usize, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), p.scalars[1],
        p.scalars[2],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, n as i32, x.iwarn, x.nminr as i32]);
        p.mats.push(hsv_col(n, &x.hsv));
    }
    Status::from_result(&r)
}

fn ab09cd_fortran(p: &mut Problem) -> Status {
    let [dico, equil, ordsel, mut nr] = p.ints[..4] else { unreachable!() };
    let (dico, equil, ordsel) = (pick(&DICO, dico).1, pick(&EQUIL, equil).1, pick(&ORDSEL, ordsel).1);
    let (mut tol1, mut tol2) = (p.scalars[1], p.scalars[2]);
    let nn = p.mats[0].nrows();
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mm, pp) = (b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut iwarn, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b).max(dim(nn.max(1))), ld(c), ld(d));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + mm + pp + 2];
    let mut lw = ldwork(nn, mm, pp);
    let mut dwork = vec![0.0; lw as usize];
    unsafe {
        ffi::ab09cd_(
            &dico, &equil, &ordsel, &mut n, &mut m, &mut p_, &mut nr, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, hsv.as_mut_ptr(), &mut tol1, &mut tol2, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut lw, &mut iwarn, &mut info, 1, 1, 1,
        );
    }
    if info == 0 {
        // The quick return (MIN(N,M,P) = 0) leaves HSV unset; the port returns zeros.
        if nn.min(mm).min(pp) == 0 {
            hsv.iter_mut().for_each(|h| *h = 0.0);
        }
        p.ints.extend([nr, nn as i32, iwarn, iwork[0]]);
        p.mats.push(hsv_col(nn, &hsv));
    }
    Status::from_info(info)
}

/// Fixed NR = 4 > N = 3: Rust "NR", Fortran INFO = -7.
fn cd_bad_nr() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.0, 0.1, 0.0], ints: vec![0, 0, 0, 4] }
}

/// TOL2 = 0.2 > TOL1 = 0.1: Rust "TOL2", Fortran INFO = -18.
fn cd_bad_tol2() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.0, 0.1, 0.2], ints: vec![0, 0, 1, 0] }
}

// ---- AB09ED: Hankel-norm approximation of the ALPHA-stable part. ----

fn ab09ed_rust(p: &mut Problem) -> Status {
    let [dico, equil, ordsel, nr] = p.ints[..4] else { unreachable!() };
    let n = p.mats[0].nrows();
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09ed(
        pick(&DICO, dico).0, pick(&EQUIL, equil).0, pick(&ORDSEL, ordsel).0, nr as usize, p.scalars[0], a.as_mut(), b.as_mut(),
        c.as_mut(), d.as_mut(), p.scalars[1], p.scalars[2],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.ns as i32, x.iwarn, x.nminr as i32]);
        p.mats.push(hsv_col(n, &x.hsv));
    }
    Status::from_result(&r)
}

fn ab09ed_fortran(p: &mut Problem) -> Status {
    let [dico, equil, ordsel, mut nr] = p.ints[..4] else { unreachable!() };
    let (dico, equil, ordsel) = (pick(&DICO, dico).1, pick(&EQUIL, equil).1, pick(&ORDSEL, ordsel).1);
    let (mut alpha, mut tol1, mut tol2) = (p.scalars[0], p.scalars[1], p.scalars[2]);
    let nn = p.mats[0].nrows();
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mm, pp) = (b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut ns, mut iwarn, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b).max(dim(nn.max(1))), ld(c), ld(d));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + mm + pp + 2];
    let mut lw = ldwork(nn, mm, pp);
    let mut dwork = vec![0.0; lw as usize];
    unsafe {
        ffi::ab09ed_(
            &dico, &equil, &ordsel, &mut n, &mut m, &mut p_, &mut nr, &mut alpha, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(),
            &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut ns, hsv.as_mut_ptr(), &mut tol1, &mut tol2,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut lw, &mut iwarn, &mut info, 1, 1, 1,
        );
    }
    if info == 0 {
        // IWORK(1) is only set by AB09CX (NS > 0); the port reports nminr = 0 otherwise.
        let nminr = if ns > 0 { iwork[0] } else { 0 };
        p.ints.extend([nr, ns, iwarn, nminr]);
        p.mats.push(hsv_col(nn, &hsv[..ns as usize]));
    }
    Status::from_info(info)
}

/// ALPHA = 1.5 > 1 for a discrete system: Rust "ALPHA", Fortran INFO = -8.
fn ed_bad_alpha() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![1.5, 0.1, 0.0], ints: vec![1, 0, 1, 0] }
}

/// TOL2 = 0.2 > TOL1 = 0.1: Rust "TOL2", Fortran INFO = -20.
fn ed_bad_tol2() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.0, 0.1, 0.2], ints: vec![0, 0, 1, 0] }
}

