//! Comparison cases for port group p34 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use crate::rng;
use rlicot::i::ib03::{ib03ad, ib03bd, Ib03Init};
use rlicot::m::mb02::Stor;
use rlicot::m::md03::Md03adAlg;

/// The linear-part columns of the Jacobian are forward differences (NF01BD,
/// step sqrt(eps)), so the vectorized la kernels' reordered sums already give
/// Jacobians that differ at ~1e-8 relative (the nf01bb case needs tol_k = 1e10).
/// Each LM step solves with J'J + par*I at small par, which amplifies that
/// further; with ITMAX <= 3 (IB03AD) or one whole step (IB03BD) the largest observed
/// x difference was 4e-5 at unit scale (iteration counts and warnings agree),
/// hence tol_k = 1e11 for both drivers. Longer runs drift onto different paths (see the TP tests).
pub const CASES: &[Case] = &[
    Case { name: "ib03ad", sizes: SCALAR_SIZES, illegal: &[ib03_bad_nobr as fn() -> Problem, ib03_bad_n], make: ib03ad_make, rust: ib03ad_rust, fortran: ib03ad_fortran, clean: ib03ad_clean, tol_k: 1e11, ..Case::DEFAULT },
    Case { name: "ib03bd", sizes: SCALAR_SIZES, illegal: &[ib03_bad_nobr as fn() -> Problem, ib03_bad_n], make: ib03bd_make, rust: ib03bd_rust, fortran: ib03bd_fortran, clean: ib03bd_clean, tol_k: 1e11, ..Case::DEFAULT },
];

// ---- IB03AD / IB03BD: Wiener system identification ----
// ints = [init, alg, nobr, n (-1 = estimate), nn, itmax1, itmax2, seed(4),
//         | n_out, nfev, njev, iwarn, iter, itercg, init_iter, init_itercg];
// scalars = [tol1, tol2, | fnorm, par, init_fnorm, init_par, rcond(5)];
// mats = [u (NSMP x M), y (NSMP x L), x (LX x 1)].
// init: 0 L, 1 S, 2 B, 3 N; alg (IB03AD): 0..4 Direct(F/P x U/L), 4 Iterative.

const NSMP: usize = 64;
const OUT: usize = 11;
const INIT_CH: [u8; 4] = [b'L', b'S', b'B', b'N'];
const INIT_RS: [Ib03Init; 4] = [Ib03Init::Linear, Ib03Init::Static, Ib03Init::Both, Ib03Init::None];

fn lx_of(m: usize, l: usize, n: usize, nn: usize) -> usize {
    (nn * (l + 2) + 1) * l + n * (l + m + 1) + l * m
}

/// IB03BD inputs: one whole-system MD03BD iteration (ITMAX2 = 1). The trust
/// region steps use pivoted QR with incremental rank estimation (TOL = N*EPS)
/// on a Jacobian whose linear-part columns are forward differences, so the
/// reference is unstable by itself after one step: perturbing the initial x by
/// 1e-14 relative changed the Fortran result after 3 iterations by 1e-2 to 2
/// (seeds 0, 3, 11, 13), as large as the Rust/Fortran differences. The first
/// step agrees; the initialization (analytic NF01BE Jacobian) keeps ITMAX1 <= 3.
fn ib03bd_make(_: usize, rng: &mut SmallRng) -> Problem {
    let mut p = ib03_make_with(rng, &[0, 1, 2, 3]);
    p.ints[6] = 1;
    p
}



/// IB03AD inputs: INIT = L or N only. The Fortran IB03AD tests a stale INFOL
/// after each initialization MD03AD call (MD03AD writes INFO), so with INIT = S
/// or B its result depends on earlier calls in the process: gdb showed seed 13
/// (INIT = B) agreeing with Rust in a fresh process and returning without the
/// initialization statistics after twelve earlier calls; INIT = S returned
/// INFO = 10*INFOL from the uninitialized INFOL. The TP test covers INIT = B.
fn ib03ad_make(_: usize, rng: &mut SmallRng) -> Problem {
    ib03_make_with(rng, &[0, 3])
}

fn ib03_make_with(rng: &mut SmallRng, inits: &[i32]) -> Problem {
    let (m, l) = (rng.random_range(1..3), rng.random_range(1..3));
    let nobr = 3;
    let init = inits[rng.random_range(0..inits.len())];
    let mut n = rng.random_range(1..nobr) as i32;
    if init % 2 == 0 && rng.random_bool(0.2) {
        n = -1;
    }
    let nn = rng.random_range(1..3);
    // Data from a stable system with a tanh output nonlinearity and a little noise.
    let ns = 2;
    let a: Vec<f64> = (0..ns).map(|_| rng.random_range(-0.7..0.7)).collect();
    let b = Mat::from_fn(ns, m, |_, _| rng.random_range(-1.0..1.0));
    let c = Mat::from_fn(l, ns, |_, _| rng.random_range(-1.0..1.0));
    let u = Mat::from_fn(NSMP, m, |_, _| rng.random_range(-1.0..1.0));
    let mut y = Mat::<f64>::zeros(NSMP, l);
    let mut xs = vec![0.0; ns];
    for k in 0..NSMP {
        for i in 0..l {
            let v: f64 = (0..ns).map(|j| c[(i, j)] * xs[j]).sum::<f64>() + 0.3 * u[(k, 0)];
            y[(k, i)] = v.tanh() + 0.01 * rng.random_range(-1.0..1.0);
        }
        xs = (0..ns).map(|j| a[j] * xs[j] + (0..m).map(|q| b[(j, q)] * u[(k, q)]).sum::<f64>()).collect();
    }
    let lx = lx_of(m, l, nobr - 1, nn);
    let x = Mat::from_fn(lx, 1, |_, _| rng.random_range(-0.5..0.5));
    let mut ints = vec![init, rng.random_range(0..5), nobr as i32, n, nn as i32, rng.random_range(1..4), rng.random_range(1..4)];
    ints.extend((0..4).map(|_| rng.random_range(0..4096)));
    ints.extend([0; 8]);
    Problem { mats: vec![u, y, x], scalars: vec![1e-4, 1e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ints }
}

fn ib03_n(p: &Problem) -> Option<usize> {
    usize::try_from(p.ints[3]).ok()
}

fn ib03_seed(p: &Problem) -> [i32; 4] {
    [p.ints[7], p.ints[8], p.ints[9], p.ints[10]]
}

fn ib03ad_alg(i: i32) -> (Md03adAlg, u8, u8) {
    match i {
        0 => (Md03adAlg::Direct(Stor::Full, Uplo::Upper), b'D', b'F'),
        1 => (Md03adAlg::Direct(Stor::Full, Uplo::Upper), b'D', b'F'),
        2 => (Md03adAlg::Direct(Stor::Packed, Uplo::Upper), b'D', b'P'),
        3 => (Md03adAlg::Direct(Stor::Packed, Uplo::Upper), b'D', b'P'),
        _ => (Md03adAlg::Iterative, b'I', b'F'),
    }
}

fn put_rcond(p: &mut Problem, rc: &[f64]) {
    for (k, v) in rc.iter().take(5).enumerate() {
        p.scalars[6 + k] = *v;
    }
}

fn ib03ad_rust(p: &mut Problem) -> Status {
    let (init, alg) = (INIT_RS[p.ints[0] as usize], ib03ad_alg(p.ints[1]).0);
    let (nobr, n, nn) = (p.ints[2] as usize, ib03_n(p), p.ints[4] as usize);
    let (it1, it2) = (p.ints[5] as usize, p.ints[6] as usize);
    let seed = ib03_seed(p);
    let (tol1, tol2) = (p.scalars[0], p.scalars[1]);
    let [u, y, x] = &mut p.mats[..] else { unreachable!() };
    let r = ib03ad(init, alg, nobr, n, nn, it1, it2, 0, u.as_ref(), y.as_ref(), x.col_as_slice_mut(0), tol1, tol2, seed);
    if let Ok(o) = &r {
        let s = o.init.unwrap_or(rlicot::i::ib03::Ib03InitStats { fnorm: 0.0, iter: 0, itercg: 0, par: 0.0 });
        p.ints[OUT..].copy_from_slice(&[o.n as i32, o.nfev as i32, o.njev as i32, o.iwarn, o.iter as i32, o.itercg as i32, s.iter as i32, s.itercg as i32]);
        p.scalars[2..6].copy_from_slice(&[o.fnorm, o.par, s.fnorm, s.par]);
        put_rcond(p, &o.rcond);
    }
    Status::from_result(&r)
}

fn ib03bd_rust(p: &mut Problem) -> Status {
    let init = INIT_RS[p.ints[0] as usize];
    let (nobr, n, nn) = (p.ints[2] as usize, ib03_n(p), p.ints[4] as usize);
    let (it1, it2) = (p.ints[5] as usize, p.ints[6] as usize);
    let seed = ib03_seed(p);
    let (tol1, tol2) = (p.scalars[0], p.scalars[1]);
    let [u, y, x] = &mut p.mats[..] else { unreachable!() };
    let r = ib03bd(init, nobr, n, nn, it1, it2, 0, u.as_ref(), y.as_ref(), x.col_as_slice_mut(0), tol1, tol2, seed);
    if let Ok(o) = &r {
        let s = o.init.unwrap_or(rlicot::i::ib03::Ib03InitStats { fnorm: 0.0, iter: 0, itercg: 0, par: 0.0 });
        p.ints[OUT..].copy_from_slice(&[o.n as i32, o.nfev as i32, o.njev as i32, o.iwarn, o.iter as i32, 0, s.iter as i32, 0]);
        p.scalars[2..6].copy_from_slice(&[o.fnorm, o.par, s.fnorm, s.par]);
        put_rcond(p, &o.rcond);
    }
    Status::from_result(&r)
}

/// Shared Fortran call of IB03AD (`ad`) or IB03BD.
fn ib03_fortran(p: &mut Problem, ad: bool) -> Status {
    let init = INIT_CH[p.ints[0] as usize];
    let (_, alg, stor) = ib03ad_alg(p.ints[1]);
    let (mut nobr, mut n, mut nn, mut it1, mut it2, mut nprint) = (p.ints[2], p.ints[3], p.ints[4], p.ints[5], p.ints[6], 0);
    let (mut tol1, mut tol2) = (p.scalars[0], p.scalars[1]);
    let (mut m, mut l, mut nsmp) = (dim(p.mats[0].ncols()), dim(p.mats[1].ncols()), dim(NSMP));
    let (mut ldu, mut ldy) = (dim(NSMP), dim(NSMP));
    let mut lx = dim(p.mats[2].nrows());
    let mut iwork = vec![0i32; 1000];
    let mut ldwork = 400_000;
    let mut dwork = vec![0.0; ldwork as usize];
    for k in 0..4 {
        dwork[k] = p.ints[7 + k] as f64;
    }
    let (mut iwarn, mut info) = (0, 0);
    let [u, y, x] = &mut p.mats[..] else { unreachable!() };
    unsafe {
        if ad {
            ffi::ib03ad_(&init, &alg, &stor, &mut nobr, &mut m, &mut l, &mut nsmp, &mut n, &mut nn, &mut it1, &mut it2, &mut nprint,
                u.as_ptr_mut(), &mut ldu, y.as_ptr_mut(), &mut ldy, x.as_ptr_mut(), &mut lx, &mut tol1, &mut tol2,
                iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1);
        } else {
            ffi::ib03bd_(&init, &mut nobr, &mut m, &mut l, &mut nsmp, &mut n, &mut nn, &mut it1, &mut it2, &mut nprint,
                u.as_ptr_mut(), &mut ldu, y.as_ptr_mut(), &mut ldy, x.as_ptr_mut(), &mut lx, &mut tol1, &mut tol2,
                iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1);
        }
    }
    if info == 0 {
        let inits = p.ints[0] == 1 || p.ints[0] == 2;
        // AD: DWORK(2:5) fnorm, iter, itercg, par; DWORK(7:10) init; DWORK(11:) rcond.
        // BD: DWORK(2:4) fnorm, iter, par; DWORK(6:8) init; DWORK(9:) rcond.
        let (fn_, it, cg, par, ib, rb) = if ad {
            (dwork[1], dwork[2], dwork[3], dwork[4], 5, 10)
        } else {
            (dwork[1], dwork[2], 0.0, dwork[3], 4, 8)
        };
        let (ifn, iit, icg, ipar) = match (inits, ad) {
            (false, _) => (0.0, 0.0, 0.0, 0.0),
            (true, true) => (dwork[ib + 1], dwork[ib + 2], dwork[ib + 3], dwork[ib + 4]),
            (true, false) => (dwork[ib + 1], dwork[ib + 2], 0.0, dwork[ib + 3]),
        };
        p.ints[OUT..].copy_from_slice(&[n, iwork[0], iwork[1], iwarn, it as i32, cg as i32, iit as i32, icg as i32]);
        p.scalars[2..6].copy_from_slice(&[fn_, par, ifn, ipar]);
        let nr = iwork[2] as usize;
        let rc: Vec<f64> = dwork[rb..rb + nr].to_vec();
        put_rcond(p, &rc);
    }
    Status::from_info(info)
}

fn ib03ad_fortran(p: &mut Problem) -> Status {
    ib03_fortran(p, true)
}

fn ib03bd_fortran(p: &mut Problem) -> Status {
    ib03_fortran(p, false)
}

/// Only the leading LX = (NN*(L+2)+1)*L + N*(L+M+1) + L*M entries of x are
/// parameters; the rest of the buffer (sized for N = NOBR-1) is untouched input.
///
/// The RCOND entries (IB01BD and IB01CD) are DTRCON / DLACN2 estimates; like
/// the ib01bd case they are dropped: they differed by up to a factor 2 (seed 16:
/// 0.36 vs 0.18) while the matrices they come from agree.
fn ib03_clean(p: &mut Problem) {
    for k in 6..11 {
        p.scalars[k] = 0.0;
    }
    let n = p.ints[OUT].max(0) as usize;
    let lx = lx_of(p.mats[0].ncols(), p.mats[1].ncols(), n, p.ints[4] as usize);
    let x = &mut p.mats[2];
    for i in lx..x.nrows() {
        x[(i, 0)] = 0.0;
    }
}

/// As [`ib03_clean`]; also the CG iteration count, whose stopping test sits on
/// a rounding-level residual comparison (seed 13: 38 Rust vs 39 Fortran
/// iterations with fnorm equal to 1e-9 relative).
fn ib03ad_clean(p: &mut Problem) {
    ib03_clean(p);
    p.ints[OUT + 5] = 0;
    p.ints[OUT + 7] = 0;
}

/// As [`ib03_clean`], and the network parameters x(1:NN*(L+2)+1)*L are replaced
/// by the model output they give (NF01AD on u, appended as mats[3]). A
/// saturated hidden neuron (tanh = -1 on every sample) makes its output weight
/// and the output bias one direction of the Jacobian null space: seed 2 ended
/// with both shifted by exactly 21.4845 between Rust and Fortran, with equal
/// residual norm (1e-12), iterations and evaluation counts. The output is
/// unique, the parameters are not; the linear part is still compared.
fn ib03bd_clean(p: &mut Problem) {
    ib03_clean(p);
    if p.ints[OUT + 1] == 0 {
        return;
    }
    let (n, nn, l) = (p.ints[OUT].max(0) as usize, p.ints[4] as usize, p.mats[1].ncols());
    let lx = lx_of(p.mats[0].ncols(), l, n, nn);
    let yh = rlicot::n::nf01::nf01ad(l, n, nn, &p.mats[2].col_as_slice(0)[..lx], p.mats[0].as_ref()).unwrap_or_else(|_| Mat::zeros(0, 0));
    let nths = (nn * (l + 2) + 1) * l;
    for i in 0..nths {
        p.mats[2][(i, 0)] = 0.0;
    }
    p.mats.push(yh);
}

/// NOBR = 0 with INIT = L is rejected by both (Fortran INFO = -4 / -2).
fn ib03_bad_nobr() -> Problem {
    let mut p = ib03bd_make(1, &mut rng(3));
    p.ints[0] = 0;
    p.ints[2] = 0;
    p
}

/// N >= NOBR with INIT = B is rejected by both (Fortran INFO = -8 / -6).
fn ib03_bad_n() -> Problem {
    let mut p = ib03bd_make(1, &mut rng(4));
    p.ints[0] = 2;
    p.ints[3] = p.ints[2];
    p
}
