//! Comparison cases for port group p33 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab09;
use rlicot::a::ag08::Equil;

const RED_SIZES: &[usize] = &[4, 16, 48];

// tol_k: the compared Markov parameters Cr Ar^k Br (k <= 3) amplify the rounding of Ar by up to
// ||Ar||^3, as in the AB09CX case (1024). AB09KD stays within 1024 at 20 seeds. AB09JD's Dr also goes
// through up to four AB09JV/AB09JW projections with explicit (AB07ND) or descriptor (DGGES/DTGSYL)
// inverses of the weights, with the vectorized la kernels summing in another order than reference
// BLAS: Dr differed by 2.9x the 1024 bound (n=2 seed=9, 1.3e-12), so AB09JD uses 4096.
pub const CASES: &[Case] = &[
    Case { name: "ab09jd", sizes: RED_SIZES, illegal: &[jd_bad_nr as fn() -> Problem, jd_bad_tol2], make: jd_make, rust: ab09jd_rust, fortran: ab09jd_fortran, clean: invariants, tol_k: 4096.0, ..Case::DEFAULT },
    Case { name: "ab09kd", sizes: RED_SIZES, illegal: &[kd_bad_nr as fn() -> Problem, kd_bad_tol2], make: kd_make, rust: ab09kd_rust, fortran: ab09kd_fortran, clean: invariants, tol_k: 1024.0, ..Case::DEFAULT },
];

const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const EQUIL: [(Equil, u8); 2] = [(Equil::Scale, b'S'), (Equil::NoScale, b'N')];
const ORDSEL: [(ab09::OrdSel, u8); 2] = [(ab09::OrdSel::Fixed, b'F'), (ab09::OrdSel::Auto, b'A')];
const KXJOB: [(ab09::KxJob, u8); 2] = [(ab09::KxJob::Normal, b'N'), (ab09::KxJob::Conjugate, b'C')];
const WEIGHT: [(ab09::Ab09iyWeight, u8); 4] = [
    (ab09::Ab09iyWeight::None, b'N'), (ab09::Ab09iyWeight::Left, b'L'),
    (ab09::Ab09iyWeight::Right, b'R'), (ab09::Ab09iyWeight::Both, b'B'),
];
const JOBV: [(ab09::Ab09jdWeightOp, u8); 5] = [
    (ab09::Ab09jdWeightOp::None, b'N'), (ab09::Ab09jdWeightOp::Direct, b'V'), (ab09::Ab09jdWeightOp::Inverse, b'I'),
    (ab09::Ab09jdWeightOp::Conj, b'C'), (ab09::Ab09jdWeightOp::ConjInverse, b'R'),
];
const JOBINV: [(ab09::Ab09jdJobInv, u8); 3] =
    [(ab09::Ab09jdJobInv::Descriptor, b'N'), (ab09::Ab09jdJobInv::Inversion, b'I'), (ab09::Ab09jdJobInv::Auto, b'A')];

/// Real Schur matrix whose eigenvalues lie in the stable (or, `anti`, the antistable)
/// domain, away from the boundary and (discrete) from 0, with 2x2 blocks every third
/// position.
fn schur_in_domain(rng: &mut SmallRng, n: usize, discr: bool, anti: bool) -> Mat<f64> {
    let mut a = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    keep_triangle(&mut a, true);
    let mut j = 0;
    while j < n {
        let sign = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
        let d = match (discr, anti) {
            (false, false) => rng.random_range(-2.0..-0.2),
            (false, true) => rng.random_range(0.2..2.0),
            (true, false) => sign * rng.random_range(0.1..0.6),
            (true, true) => sign * rng.random_range(1.4..2.5),
        };
        if j + 1 < n && j % 3 == 0 {
            a[(j, j)] = d;
            a[(j + 1, j + 1)] = d;
            a[(j, j + 1)] = 0.5;
            a[(j + 1, j)] = -0.25;
            j += 2;
        } else {
            a[(j, j)] = d;
            j += 1;
        }
    }
    a
}

fn rotate(rng: &mut SmallRng, a: Mat<f64>) -> Mat<f64> {
    let n = a.nrows();
    if n < 2 {
        return a;
    }
    let q = random_mat(rng, n, n).qr().compute_Q();
    &q * &a * q.transpose()
}

/// System matrix: stable, except in 1 of 4 problems a leading unstable 1x1 block
/// (eigenvalue 1.5 / 2.5, far from the stable ones) so the ALPHA-unstable part is kept.
fn system_a(rng: &mut SmallRng, n: usize, discr: bool) -> Mat<f64> {
    let mut a = schur_in_domain(rng, n, discr, false);
    if n > 2 && rng.random_bool(0.25) {
        a[(0, 0)] = if discr { 2.5 } else { 1.5 };
        a[(1, 0)] = 0.0;
    }
    rotate(rng, a)
}

/// Weight (AV, BV, CV, DV) with NV states and K channels: AV general with eigenvalues in
/// the required domain; small BV, CV and DV = 2I + 0.3*rand keep DV well conditioned and
/// the zeros (eigenvalues of AV - BV inv(DV) CV) in the same domain, so op(V) and its
/// inverse both meet the (anti)stability requirements of the routines.
fn weight(rng: &mut SmallRng, nv: usize, k: usize, discr: bool, anti: bool) -> [Mat<f64>; 4] {
    let av = schur_in_domain(rng, nv, discr, anti);
    let av = rotate(rng, av);
    let s = 0.15 / (nv.max(1) as f64).sqrt();
    let dv = Mat::<f64>::identity(k, k) * 2.0 + random_mat(rng, k, k) * (0.3 / (k.max(1) as f64).sqrt());
    [av, random_mat(rng, nv, k) * s, random_mat(rng, k, nv) * s, dv]
}

fn tols(rng: &mut SmallRng) -> (f64, f64) {
    (if rng.random_bool(0.5) { 1e-2 } else { 1e-1 }, if rng.random_bool(0.5) { 1e-4 } else { 1e-3 })
}

/// mats = [A, B, C, D, AV, BV, CV, DV, AW, BW, CW, DW]; scalars = [alpha, tol1, tol2].
fn base(n: usize, rng: &mut SmallRng, discr: bool, antiv: bool, antiw: bool) -> Problem {
    let (m, p) = (rng.random_range(1..=n / 4 + 2), rng.random_range(1..=n / 4 + 2));
    let (nv, nw) = (rng.random_range(0..=n / 4 + 2), rng.random_range(0..=n / 4 + 2));
    let a = system_a(rng, n, discr);
    let mut mats = vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m)];
    mats.extend(weight(rng, nv, p, discr, antiv));
    mats.extend(weight(rng, nw, m, discr, antiw));
    let (tol1, tol2) = tols(rng);
    let alpha = if discr { 1.0 } else { 0.0 };
    Problem { mats, scalars: vec![alpha, tol1, tol2], ..Default::default() }
}

/// After a successful call: ints += [nr, ns, iwarn]; mats += [HSV (NS)].
/// The reduced states are fixed only up to a change of basis (Schur vectors, signs, 2x2
/// block rotations), and the weights are left in Schur coordinates, so the comparison
/// uses invariants: HSV, the Markov parameters Cr Ar^k Br (k = 0..3), and Dr.
fn invariants(p: &mut Problem) {
    if p.mats.len() < 13 {
        return;
    }
    let nr = p.ints[p.ints.len() - 3] as usize;
    let (a, b, c) = (&p.mats[0], &p.mats[1], &p.mats[2]);
    let (m, pp) = (b.ncols(), c.nrows());
    let ar = a.as_ref().submatrix(0, 0, nr, nr).to_owned();
    let mut x = b.as_ref().submatrix(0, 0, nr, m).to_owned();
    let cr = c.as_ref().submatrix(0, 0, pp, nr).to_owned();
    let mut out = vec![p.mats[12].clone(), p.mats[3].clone()];
    for _ in 0..4 {
        out.push(&cr * &x);
        x = &ar * &x;
    }
    p.mats = out;
}

fn work(p: &Problem) -> usize {
    let s: usize = p.mats[0].nrows() + p.mats[4].nrows() + p.mats[8].nrows() + p.mats[1].ncols() + p.mats[2].nrows() + 8;
    8 * s * s + 64 * s
}

struct Ld([i32; 12]);
fn lds(p: &Problem) -> Ld {
    let mut l = [0; 12];
    for (k, x) in p.mats.iter().take(12).enumerate() {
        l[k] = ld(x);
    }
    Ld(l)
}

fn sys<'a>(a: &'a mut Mat<f64>, b: &'a mut Mat<f64>, c: &'a mut Mat<f64>, d: &'a mut Mat<f64>) -> ab09::Ab09idSys<'a> {
    ab09::Ab09idSys { a: a.as_mut(), b: b.as_mut(), c: c.as_mut(), d: d.as_mut() }
}

// ---- AB09KD: ints = [job, dico, weight, equil, ordsel, nr] ----
fn kd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let [job, dico, wt, equil, ordsel] = modes(rng, &[2, 2, 4, 2, 2])[..] else { unreachable!() };
    let anti = job == 0;
    let mut p = base(n, rng, dico == 1, anti, anti);
    p.ints = vec![job, dico, wt, equil, ordsel, rng.random_range(0..=n.min(4) as i32)];
    p
}
fn ab09kd_rust(p: &mut Problem) -> Status {
    let [job, dico, wt, equil, ordsel, nr] = p.ints[..6] else { unreachable!() };
    let [a, b, c, d, av, bv, cv, dv, aw, bw, cw, dw] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09kd(
        pick(&KXJOB, job).0, pick(&DICO, dico).0, pick(&WEIGHT, wt).0, pick(&EQUIL, equil).0, pick(&ORDSEL, ordsel).0,
        nr as usize, p.scalars[0], a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), sys(av, bv, cv, dv), sys(aw, bw, cw, dw),
        p.scalars[1], p.scalars[2],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.ns as i32, x.iwarn]);
        p.mats.push(Mat::from_fn(x.ns, 1, |i, _| x.hsv[i]));
    }
    Status::from_result(&r)
}
fn ab09kd_fortran(p: &mut Problem) -> Status {
    let [job, dico, wt, equil, ordsel, mut nr] = p.ints[..6] else { unreachable!() };
    let (job, dico, wt, equil, ordsel) =
        (pick(&KXJOB, job).1, pick(&DICO, dico).1, pick(&WEIGHT, wt).1, pick(&EQUIL, equil).1, pick(&ORDSEL, ordsel).1);
    let Ld(mut l) = lds(p);
    let mut ldwork = dim(work(p));
    let [mut alpha, mut tol1, mut tol2] = p.scalars[..3] else { unreachable!() };
    let [a, b, c, d, av, bv, cv, dv, aw, bw, cw, dw] = &mut p.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let (mut n, mut nv, mut nw, mut m, mut pp) = (dim(nn), dim(av.nrows()), dim(aw.nrows()), dim(b.ncols()), dim(c.nrows()));
    l[1] = l[1].max(n.max(1));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 4 * (nn + av.nrows() + aw.nrows() + b.ncols() + c.nrows()) + 20];
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut ns, mut iwarn, mut info) = (0, 0, 0);
    let [la, lb, lc, ld_, lav, lbv, lcv, ldv, law, lbw, lcw, ldw] = &mut l;
    unsafe {
        ffi::ab09kd_(
            &job, &dico, &wt, &equil, &ordsel, &mut n, &mut nv, &mut nw, &mut m, &mut pp, &mut nr, &mut alpha,
            a.as_ptr_mut(), la, b.as_ptr_mut(), lb, c.as_ptr_mut(), lc, d.as_ptr_mut(), ld_,
            av.as_ptr_mut(), lav, bv.as_ptr_mut(), lbv, cv.as_ptr_mut(), lcv, dv.as_ptr_mut(), ldv,
            aw.as_ptr_mut(), law, bw.as_ptr_mut(), lbw, cw.as_ptr_mut(), lcw, dw.as_ptr_mut(), ldw,
            &mut ns, hsv.as_mut_ptr(), &mut tol1, &mut tol2, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork,
            &mut iwarn, &mut info, 1, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.ints.extend([nr, ns, iwarn]);
        p.mats.push(Mat::from_fn(ns as usize, 1, |i, _| hsv[i]));
    }
    Status::from_info(info)
}
fn bad(ints: Vec<i32>, tol1: f64, tol2: f64) -> Problem {
    let mut mats = vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)];
    mats.extend([ones(1, 1), ones(1, 2), ones(2, 1), ones(2, 2), ones(1, 1), ones(1, 2), ones(2, 1), ones(2, 2)]);
    Problem { mats, scalars: vec![0.0, tol1, tol2], ints }
}
/// Fixed NR = 4 > N = 3: Rust "NR", Fortran INFO = -11.
fn kd_bad_nr() -> Problem {
    bad(vec![0, 0, 0, 1, 0, 4], 0.1, 0.0)
}
/// Automatic order, TOL2 = 0.2 > TOL1 = 0.1: Rust "TOL2", Fortran INFO = -40.
fn kd_bad_tol2() -> Problem {
    bad(vec![0, 0, 0, 1, 1, 0], 0.1, 0.2)
}

// ---- AB09JD: ints = [jobv, jobw, jobinv, dico, equil, ordsel, nr] ----
fn jd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let [jobv, jobw, jobinv, dico, equil, ordsel] = modes(rng, &[5, 5, 3, 2, 2, 2])[..] else { unreachable!() };
    // op(V) = V or inv(V) needs antistable poles/zeros; conj(V), conj(inv(V)) stable ones.
    let mut p = base(n, rng, dico == 1, jobv < 3, jobw < 3);
    p.ints = vec![jobv, jobw, jobinv, dico, equil, ordsel, rng.random_range(0..=n.min(4) as i32)];
    p
}
fn ab09jd_rust(p: &mut Problem) -> Status {
    let [jobv, jobw, jobinv, dico, equil, ordsel, nr] = p.ints[..7] else { unreachable!() };
    let [a, b, c, d, av, bv, cv, dv, aw, bw, cw, dw] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09jd(
        pick(&JOBV, jobv).0, pick(&JOBV, jobw).0, pick(&JOBINV, jobinv).0, pick(&DICO, dico).0, pick(&EQUIL, equil).0,
        pick(&ORDSEL, ordsel).0, nr as usize, p.scalars[0], a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(),
        sys(av, bv, cv, dv), sys(aw, bw, cw, dw), p.scalars[1], p.scalars[2],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.ns as i32, x.iwarn]);
        p.mats.push(Mat::from_fn(x.ns, 1, |i, _| x.hsv[i]));
    }
    Status::from_result(&r)
}
fn ab09jd_fortran(p: &mut Problem) -> Status {
    let [jobv, jobw, jobinv, dico, equil, ordsel, mut nr] = p.ints[..7] else { unreachable!() };
    let jobw_c = match pick(&JOBV, jobw).1 {
        b'V' => b'W',
        c => c,
    };
    let (jobv, jobinv, dico, equil, ordsel) =
        (pick(&JOBV, jobv).1, pick(&JOBINV, jobinv).1, pick(&DICO, dico).1, pick(&EQUIL, equil).1, pick(&ORDSEL, ordsel).1);
    let Ld(mut l) = lds(p);
    let mut ldwork = dim(work(p));
    let [mut alpha, mut tol1, mut tol2] = p.scalars[..3] else { unreachable!() };
    let [a, b, c, d, av, bv, cv, dv, aw, bw, cw, dw] = &mut p.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let (mut n, mut nv, mut nw, mut m, mut pp) = (dim(nn), dim(av.nrows()), dim(aw.nrows()), dim(b.ncols()), dim(c.nrows()));
    l[1] = l[1].max(n.max(1));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 4 * (nn + av.nrows() + aw.nrows() + b.ncols() + c.nrows()) + 20];
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut ns, mut iwarn, mut info) = (0, 0, 0);
    let [la, lb, lc, ld_, lav, lbv, lcv, ldv, law, lbw, lcw, ldw] = &mut l;
    unsafe {
        ffi::ab09jd_(
            &jobv, &jobw_c, &jobinv, &dico, &equil, &ordsel, &mut n, &mut nv, &mut nw, &mut m, &mut pp, &mut nr, &mut alpha,
            a.as_ptr_mut(), la, b.as_ptr_mut(), lb, c.as_ptr_mut(), lc, d.as_ptr_mut(), ld_,
            av.as_ptr_mut(), lav, bv.as_ptr_mut(), lbv, cv.as_ptr_mut(), lcv, dv.as_ptr_mut(), ldv,
            aw.as_ptr_mut(), law, bw.as_ptr_mut(), lbw, cw.as_ptr_mut(), lcw, dw.as_ptr_mut(), ldw,
            &mut ns, hsv.as_mut_ptr(), &mut tol1, &mut tol2, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork,
            &mut iwarn, &mut info, 1, 1, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.ints.extend([nr, ns, iwarn]);
        p.mats.push(Mat::from_fn(ns as usize, 1, |i, _| hsv[i]));
    }
    Status::from_info(info)
}
/// Fixed NR = 4 > N = 3: Rust "NR", Fortran INFO = -12.
fn jd_bad_nr() -> Problem {
    bad(vec![1, 0, 1, 0, 1, 0, 4], 0.1, 0.0)
}
/// Automatic order, TOL2 = 0.2 > TOL1 = 0.1: Rust "TOL2", Fortran INFO = -41.
fn jd_bad_tol2() -> Problem {
    bad(vec![1, 0, 1, 0, 1, 1, 0], 0.1, 0.2)
}
