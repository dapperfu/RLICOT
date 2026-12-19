//! Comparison cases for port group p26 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab09::{self, Ab09idSys, Ab09iyGrammian, Ab09iyWeight, OrdSel, ReductionJob};
use rlicot::a::ag08::Equil;

/// Sizes for the Riccati/SVD-based reducers.
const RED_SIZES: &[usize] = &[4, 16, 64];

// The reduced models pass through Grammian factors (and, for AB09HD, a Riccati
// solution), hence the large tol_k as for ab09hy.
pub const CASES: &[Case] = &[
    Case { name: "ab09hd", sizes: RED_SIZES, illegal: &[ab09hd_bad_p as fn() -> Problem, ab09hd_bad_beta], make: ab09hd_make, rust: ab09hd_rust, fortran: ab09hd_fortran, clean: ab09hd_clean, tol_k: 4096.0, ..Case::DEFAULT },
    Case { name: "ab09id", sizes: RED_SIZES, illegal: &[ab09id_bad_alphac as fn() -> Problem, ab09id_bad_nr], make: ab09id_make, rust: ab09id_rust, fortran: ab09id_fortran, clean: ab09id_clean, tol_k: 4096.0, ..Case::DEFAULT },
];

const JOB: [(ReductionJob, u8); 4] =
    [(ReductionJob::Bta, b'B'), (ReductionJob::BtaFree, b'F'), (ReductionJob::Spa, b'S'), (ReductionJob::SpaFree, b'P')];
const EQUIL: [(Equil, u8); 2] = [(Equil::Scale, b'S'), (Equil::NoScale, b'N')];
const ORDSEL: [(OrdSel, u8); 2] = [(OrdSel::Fixed, b'F'), (OrdSel::Auto, b'A')];
const GRAM: [(Ab09iyGrammian, u8); 2] = [(Ab09iyGrammian::Standard, b'S'), (Ab09iyGrammian::Enhanced, b'E')];
const WEIGHT: [(Ab09iyWeight, u8); 4] =
    [(Ab09iyWeight::None, b'N'), (Ab09iyWeight::Left, b'L'), (Ab09iyWeight::Right, b'R'), (Ab09iyWeight::Both, b'B')];

fn work(s: usize) -> usize {
    16 * (s + 1) * (s + 1) + 64 * (s + 1)
}

fn lead(a: &Mat<f64>, r: usize, c: usize) -> Mat<f64> {
    a.as_ref().submatrix(0, 0, r, c).to_owned()
}

/// Real Schur matrix whose diagonal blocks are each ALPHA-unstable with
/// probability 0.3 (every third position starts a 2-by-2 block). Returns the
/// number of unstable eigenvalues too. Eigenvalues stay well away from the
/// ALPHA boundary used by the cases (-0.1..0 or 0.9..1).
fn mixed_schur(rng: &mut SmallRng, n: usize, discr: bool) -> (Mat<f64>, usize) {
    // Off-diagonal part scaled by 1/n keeps A far from normal-matrix trouble.
    let mut a = random_mat(rng, n, n) * faer::Scale(1.0 / (n.max(1) as f64));
    keep_triangle(&mut a, true);
    let (mut j, mut nu) = (0, 0);
    while j < n {
        let unst = rng.random_bool(0.3);
        let d = match (discr, unst) {
            (false, false) => rng.random_range(-2.0..-0.2),
            (false, true) => rng.random_range(0.2..2.0),
            (true, false) => rng.random_range(-0.6..0.6),
            (true, true) => rng.random_range(1.3..2.0) * if rng.random_bool(0.5) { 1.0 } else { -1.0 },
        };
        let k = if j + 1 < n && j % 3 == 0 { 2 } else { 1 };
        if k == 2 {
            a[(j, j)] = d;
            a[(j + 1, j + 1)] = d;
            a[(j, j + 1)] = if discr { 0.3 } else { 1.0 };
            a[(j + 1, j)] = if discr { -0.2 } else { -0.5 };
        } else {
            a[(j, j)] = d;
        }
        if unst {
            nu += k;
        }
        j += k;
    }
    (a, nu)
}

fn alpha_for(rng: &mut SmallRng, discr: bool) -> f64 {
    match (discr, rng.random_bool(0.5)) {
        (false, true) => 0.0,
        (false, false) => -0.1,
        (true, true) => 1.0,
        (true, false) => 0.9,
    }
}

/// Reduced model `(Ar, Br, Cr, Dr)` in mats[0..4] (HSV in mats[4]), trimmed to NR.
/// The stable states come from SVD bases fixed only up to sign, so for N <= 5 Ar, Br,
/// Cr are compared entrywise in absolute value. For N > 5 the two TB01KD (DGEES /
/// DTREXC) implementations can also pick different, equally valid bases for 2x2 Schur
/// blocks (see tb01kd_clean in p15.rs), so only similarity invariants are kept there.
/// Always appended: trace(Ar), trace(Ar^2) and the Markov parameters Cr*Br, Cr*Ar*Br.
/// `b_valid = false` drops everything that depends on Br and Dr (see ab09hd_clean).
fn clean_reduced(p: &mut Problem, nr: usize, b_valid: bool) {
    let n = p.mats[0].nrows();
    let m = p.mats[1].ncols();
    let a = lead(&p.mats[0], nr, nr);
    let b = lead(&p.mats[1], nr, m);
    let c = p.mats[2].as_ref().subcols(0, nr).to_owned();
    let a2 = &a * &a;
    let tr = Mat::from_fn(1, 2, |_, j| (0..nr).map(|i| if j == 0 { a[(i, i)] } else { a2[(i, i)] }).sum());
    let abs = |x: &Mat<f64>| Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)].abs());
    let mut out = vec![p.mats[4].clone(), tr];
    if n <= 5 {
        out.extend([abs(&a), abs(&c)]);
        if b_valid {
            out.push(abs(&b));
        }
    }
    if b_valid {
        out.extend([&c * &b, &c * &a * &b, p.mats[3].clone()]);
    }
    p.mats = out;
}

/// Leading dimension the Fortran checks accept also for arrays with no columns.
fn ldf(a: &Mat<f64>) -> i32 {
    if a.ncols() == 0 { dim(a.nrows().max(1)) } else { ld(a) }
}

// ---- AB09HD. mats = [A, B, C, D] + [HSV]; ints = [dico, job, equil, ordsel, nr] + [nr, ns, nmin, iwarn];
//      scalars = [alpha, beta, tol1, tol2] ----

fn ab09hd_make(n: usize, rng: &mut SmallRng) -> Problem {
    // At order 64 the Riccati-based Grammian factors of random systems lose up to
    // 1e-6 relative accuracy on both sides (conditioning, not a port difference);
    // HSV differ by 1e-8 already at order 24, so orders are capped at 12.
    let n = n.min(12);
    let [dico, job, equil, ordsel] = modes(rng, &[2, 4, 2, 2])[..] else { unreachable!() };
    let discr = dico == 1;
    let (a, nu) = mixed_schur(rng, n, discr);
    let beta = if rng.random_bool(0.5) { 0.0 } else { rng.random_range(0.1..1.0) };
    let pp = rng.random_range(1..=n / 4 + 2);
    let m = if beta == 0.0 { pp + rng.random_range(0..=2) } else { rng.random_range(1..=n / 4 + 2) };
    let mut d = random_mat(rng, pp, m);
    if beta == 0.0 {
        for i in 0..pp {
            d[(i, m - pp + i)] += 2.0;
        }
    }
    // Fixed orders keep only a few stable states: states with tiny HSV are scaled by
    // 1/sqrt(HSV) and make both reduced models ill-conditioned.
    let nr = nu + rng.random_range(0..=(n - nu).min(3));
    let tol1 = if rng.random_bool(0.5) { 1e-2 } else { 1e-1 };
    let tol2 = if rng.random_bool(0.5) { 1e-4 } else { 1e-3 };
    Problem {
        mats: vec![a, random_mat(rng, n, m), random_mat(rng, pp, n), d],
        scalars: vec![alpha_for(rng, discr), beta, tol1, tol2],
        ints: vec![dico, job, equil, ordsel, nr as i32],
    }
}

fn ab09hd_rust(p: &mut Problem) -> Status {
    let [dico, job, equil, ordsel, nr] = p.ints[..5] else { unreachable!() };
    let [alpha, beta, tol1, tol2] = p.scalars[..4] else { unreachable!() };
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09hd(
        pick(&DICO, dico).0, pick(&JOB, job).0, pick(&EQUIL, equil).0, pick(&ORDSEL, ordsel).0, nr as usize, alpha,
        beta, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), tol1, tol2,
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.ns as i32, x.nmin as i32, x.iwarn]);
        p.mats.push(Mat::from_fn(x.ns, 1, |i, _| x.hsv[i]));
    }
    Status::from_result(&r)
}

fn ab09hd_fortran(p: &mut Problem) -> Status {
    let [dico, job, equil, ordsel, mut nr] = p.ints[..5] else { unreachable!() };
    let (dico, job, equil, ordsel) = (pick(&DICO, dico).1, pick(&JOB, job).1, pick(&EQUIL, equil).1, pick(&ORDSEL, ordsel).1);
    let [mut alpha, mut beta, mut tol1, mut tol2] = p.scalars[..4] else { unreachable!() };
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut ns, mut iwarn, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + 2];
    let mut bwork = vec![0i32; 2 * nn + 2];
    let mut ldwork = dim(work(nn + mm + 2 * pp));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09hd_(
            &dico, &job, &equil, &ordsel, &mut n, &mut m, &mut p_, &mut nr, &mut alpha, &mut beta, a.as_ptr_mut(),
            &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut ns,
            hsv.as_mut_ptr(), &mut tol1, &mut tol2, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork,
            bwork.as_mut_ptr(), &mut iwarn, &mut info, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.ints.extend([nr, ns, iwork[0], iwarn]);
        p.mats.push(Mat::from_fn(ns as usize, 1, |i, _| hsv[i]));
    }
    Status::from_info(info)
}

/// Fortran-reference bug: for DICO = 'D' the final AB04MD call gets DWORK(1) as its
/// workspace, which overlaps the buffers holding Br and Dr (DWORK(KB), KB = 1, and
/// DWORK(KD)), so DGETRI overwrites them and the Fortran Br/Dr are garbage (the port
/// keeps them). Br and Dr are therefore compared only for continuous-time systems.
fn ab09hd_clean(p: &mut Problem) {
    let nr = p.ints[5] as usize;
    let b_valid = p.ints[0] == 0;
    clean_reduced(p, nr, b_valid);
}

/// BETA = 0 and P = 2 > M = 1: Rust "P", Fortran INFO = -7.
fn ab09hd_bad_p() -> Problem {
    Problem {
        mats: vec![ones(2, 2), ones(2, 1), ones(2, 2), ones(2, 1)],
        scalars: vec![0.0, 0.0, 0.1, 0.0],
        ints: vec![0, 0, 1, 1, 0],
    }
}

/// BETA < 0: Rust "BETA", Fortran INFO = -10.
fn ab09hd_bad_beta() -> Problem {
    Problem {
        mats: vec![ones(2, 2), ones(2, 1), ones(1, 2), ones(1, 1)],
        scalars: vec![0.0, -1.0, 0.1, 0.0],
        ints: vec![0, 0, 1, 1, 0],
    }
}

// ---- AB09ID. mats = [A, B, C, D, AV, BV, CV, DV, AW, BW, CW, DW] + [HSV];
//      ints = [dico, jobc, jobo, job, weight, equil, ordsel, nr] + [nr, ns, nmin, nvr, nwr, iwarn];
//      scalars = [alpha, alphac, alphao, tol1, tol2] ----

fn ab09id_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2, 2, 4, 4, 2, 2]);
    // Fortran-reference quirk (see ab09iy in p18): for DICO = 'D', JOBO = 'E' with left
    // weighting the Fortran AB09IY R does not solve its Lyapunov equation; not compared.
    if ints[0] == 1 && (ints[4] == 1 || ints[4] == 3) {
        ints[2] = 0;
    }
    let discr = ints[0] == 1;
    let (a, nu) = mixed_schur(rng, n, discr);
    let (m, pp) = (rng.random_range(1..=n / 4 + 2), rng.random_range(1..=n / 4 + 2));
    // Fortran-reference bug: AB09ID passes LDDR = PV to SB08CD, which rejects PV = 0
    // (LDDR >= 1) and AB09ID then returns INFO = -16; PV >= 1 is used.
    let (nv, pv) = (rng.random_range(0..=n / 2 + 1), rng.random_range(1..=3));
    let (nw, mw) = (rng.random_range(0..=n / 2 + 1), rng.random_range(0..=3));
    let (av, _) = mixed_schur(rng, nv, discr);
    let (aw, _) = mixed_schur(rng, nw, discr);
    let alpha = |rng: &mut SmallRng| match rng.random_range(0..4) {
        0 => 0.0,
        1 => 1.0,
        _ => rng.random_range(-1.0..1.0),
    };
    let (alphac, alphao) = (alpha(rng), alpha(rng));
    let nr = nu + rng.random_range(0..=(n - nu).min(3));
    ints.push(nr as i32);
    let tol1 = if rng.random_bool(0.5) { 1e-2 } else { 1e-1 };
    let tol2 = if rng.random_bool(0.5) { 1e-4 } else { 1e-3 };
    Problem {
        mats: vec![
            a, random_mat(rng, n, m), random_mat(rng, pp, n), random_mat(rng, pp, m),
            av, random_mat(rng, nv, pp), random_mat(rng, pv, nv), random_mat(rng, pv, pp),
            aw, random_mat(rng, nw, mw), random_mat(rng, m, nw), random_mat(rng, m, mw),
        ],
        scalars: vec![alpha_for(rng, discr), alphac, alphao, tol1, tol2],
        ints,
    }
}

fn ab09id_rust(p: &mut Problem) -> Status {
    let [dico, jobc, jobo, job, weight, equil, ordsel, nr] = p.ints[..8] else { unreachable!() };
    let [alpha, alphac, alphao, tol1, tol2] = p.scalars[..5] else { unreachable!() };
    let [a, b, c, d, av, bv, cv, dv, aw, bw, cw, dw] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09id(
        pick(&DICO, dico).0, pick(&GRAM, jobc).0, pick(&GRAM, jobo).0, pick(&JOB, job).0, pick(&WEIGHT, weight).0,
        pick(&EQUIL, equil).0, pick(&ORDSEL, ordsel).0, nr as usize, alpha, alphac, alphao, a.as_mut(), b.as_mut(),
        c.as_mut(), d.as_mut(), Ab09idSys { a: av.as_mut(), b: bv.as_mut(), c: cv.as_mut(), d: dv.as_mut() },
        Ab09idSys { a: aw.as_mut(), b: bw.as_mut(), c: cw.as_mut(), d: dw.as_mut() }, tol1, tol2,
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.ns as i32, x.nmin as i32, x.nvr as i32, x.nwr as i32, x.iwarn]);
        p.mats.push(Mat::from_fn(x.ns, 1, |i, _| x.hsv[i]));
    }
    Status::from_result(&r)
}

fn ab09id_fortran(p: &mut Problem) -> Status {
    let [dico, jobc, jobo, job, weight, equil, ordsel, mut nr] = p.ints[..8] else { unreachable!() };
    let (dico, jobc, jobo, job, weight, equil, ordsel) = (
        pick(&DICO, dico).1, pick(&GRAM, jobc).1, pick(&GRAM, jobo).1, pick(&JOB, job).1, pick(&WEIGHT, weight).1,
        pick(&EQUIL, equil).1, pick(&ORDSEL, ordsel).1,
    );
    let [mut alpha, mut alphac, mut alphao, mut tol1, mut tol2] = p.scalars[..5] else { unreachable!() };
    let [a, b, c, d, av, bv, cv, dv, aw, bw, cw, dw] = &mut p.mats[..] else { unreachable!() };
    let (nn, mm, pp, nv, pv, nw, mw) = (a.nrows(), b.ncols(), c.nrows(), av.nrows(), cv.nrows(), aw.nrows(), bw.ncols());
    let (mut n, mut m, mut p_, mut nvi, mut pvi, mut nwi, mut mwi) = (dim(nn), dim(mm), dim(pp), dim(nv), dim(pv), dim(nw), dim(mw));
    let (mut ns, mut iwarn, mut info) = (0, 0, 0);
    let mut l = [ld(a), ld(b), ld(c), ld(d), ldf(av), ldf(bv), ldf(cv), ldf(dv), ldf(aw), ldf(bw), ldf(cw), ldf(dw)];
    let [lda, ldb, ldc, ldd, ldav, ldbv, ldcv, lddv, ldaw, ldbw, ldcw, lddw] = &mut l;
    let mut hsv = vec![0.0; nn.max(1)];
    let s = nn + nv + nw + mm + pp + pv + mw + 2;
    let mut iwork = vec![0i32; 2 * s];
    let mut ldwork = dim(work(s));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09id_(
            &dico, &jobc, &jobo, &job, &weight, &equil, &ordsel, &mut n, &mut m, &mut p_, &mut nvi, &mut pvi, &mut nwi,
            &mut mwi, &mut nr, &mut alpha, &mut alphac, &mut alphao, a.as_ptr_mut(), lda, b.as_ptr_mut(), ldb,
            c.as_ptr_mut(), ldc, d.as_ptr_mut(), ldd, av.as_ptr_mut(), ldav, bv.as_ptr_mut(), ldbv, cv.as_ptr_mut(),
            ldcv, dv.as_ptr_mut(), lddv, aw.as_ptr_mut(), ldaw, bw.as_ptr_mut(), ldbw, cw.as_ptr_mut(), ldcw,
            dw.as_ptr_mut(), lddw, &mut ns, hsv.as_mut_ptr(), &mut tol1, &mut tol2, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.ints.extend([nr, ns, iwork[0], iwork[1], iwork[2], iwarn]);
        p.mats.push(Mat::from_fn(ns as usize, 1, |i, _| hsv[i]));
    }
    Status::from_info(info)
}

/// The weights hold coprime factors whose state bases are fixed only up to
/// rounding-level choices; only their orders (NVR, NWR) are compared.
fn ab09id_clean(p: &mut Problem) {
    let nr = p.ints[8] as usize;
    p.mats.drain(4..12);
    clean_reduced(p, nr, true);
}

/// |ALPHAC| > 1: Rust "ALPHAC", Fortran INFO = -17.
fn ab09id_bad_alphac() -> Problem {
    let z = || Mat::<f64>::zeros(0, 0);
    Problem {
        mats: vec![ones(2, 2), ones(2, 1), ones(1, 2), ones(1, 1), z(), Mat::zeros(0, 1), z(), Mat::zeros(0, 1), z(), z(), Mat::zeros(1, 0), Mat::zeros(1, 0)],
        scalars: vec![0.0, 2.0, 0.0, 0.1, 0.0],
        ints: vec![0, 0, 0, 0, 0, 1, 1, 0],
    }
}

/// Fixed NR = 3 > N = 2: Rust "NR", Fortran INFO = -15.
fn ab09id_bad_nr() -> Problem {
    let mut p = ab09id_bad_alphac();
    p.scalars[1] = 0.0;
    p.ints = vec![0, 0, 0, 0, 0, 1, 0, 3];
    p
}
