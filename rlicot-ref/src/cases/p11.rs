//! Comparison cases for port group p11 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::m::mb02::RankCond;
use rlicot::m::mc03::mc03nd;
use rlicot::m::md03::md03bb;
use rlicot::n::nf01::{nf01bb, nf01bf, nf01bq, nf01br_nranks, Nf01bbOut, Nf01bfOut, Nf01brCond};

/// Purpose: Comparison cases for MC03ND, MD03BB, NF01BB, NF01BF and NF01BQ.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "mc03nd", sizes: &[8, 32], make: mc03nd_make, illegal: &[mc03nd_bad_dp], rust: mc03nd_rust, fortran: mc03nd_fortran, clean: mc03nd_clean, tol_k: 1024.0, ..Case::DEFAULT },
    Case { name: "md03bb", make: md03bb_make, illegal: &[md03bb_bad_delta], rust: md03bb_rust, fortran: md03bb_fortran, tol_k: 64.0, ..Case::DEFAULT },
    // The Jacobian is a forward difference (NF01BD); see the nf01bd case for the bound.
    Case { name: "nf01bb", sizes: &[8, 64], make: nf01bb_make, rust: nf01bb_rust, fortran: nf01bb_fortran, tol_k: 1e10, ..Case::DEFAULT },
    Case { name: "nf01bf", sizes: &[8, 64], make: nf01bb_make, rust: nf01bf_rust, fortran: nf01bf_fortran, tol_k: 1e10, ..Case::DEFAULT },
    Case { name: "nf01bq", make: nf01bq_make, illegal: &[nf01bq_bad_cond], rust: nf01bq_rust, fortran: nf01bq_fortran, tol_k: 64.0, ..Case::DEFAULT },
];

fn col(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

fn colv(m: &Mat<f64>) -> Vec<f64> {
    (0..m.nrows()).map(|i| m[(i, 0)]).collect()
}

/// Copy `a` into a buffer with at least one row and column (Fortran LD >= 1).
fn padded(a: &Mat<f64>) -> Mat<f64> {
    let mut b = Mat::<f64>::zeros(a.nrows().max(1), a.ncols().max(1));
    b.as_mut().submatrix_mut(0, 0, a.nrows(), a.ncols()).copy_from(a);
    b
}

// ---------------------------------------------------------------- MC03ND
// ints: [mp, np, dp | dk, gam...]; mats: [P(0) .. P(dp) | nullsp, K(0) .. K(dk)]

fn mc03nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mp = if n == 0 { 0 } else { rng.random_range(1..=n.min(4)) };
    let np = mp + rng.random_range(0..3usize);
    let dp = rng.random_range(1..4usize);
    // Dense nonzero entries. With exactly zero columns the eps part of the pencil can have
    // no rows (NRA = 0); MC03NY then returns without writing VEPS and the Fortran MC03ND
    // builds NULLSP from uninitialised workspace, so such inputs are not compared.
    let mats = (0..=dp)
        .map(|_| Mat::from_fn(mp, np, |_, _| rng.random_range(1..4) as f64 * if rng.random_range(0..2) == 0 { -1.0 } else { 1.0 }))
        .collect();
    Problem { mats, ints: vec![mp as i32, np as i32, dp as i32], ..Default::default() }
}

fn mc03nd_bad_dp() -> Problem {
    // DP = 0 (a single coefficient) is rejected by both.
    Problem { mats: vec![Mat::zeros(2, 3)], ints: vec![2, 3, 0], ..Default::default() }
}

/// Purpose: Fix the sign of each nullspace basis vector before comparison.
/// Rationale: The basis is unique only up to the sign of each vector. A pivot that is
/// zero up to rounding (e.g. 5e-16 vs 9e-16 entries of the same result) can flip a
/// Householder reflector between the Rust and Fortran builds, and the whole vector
/// with it; both results then satisfy P(s)K(s) = 0 to 1e-14. Each NULLSP column is
/// one vector coefficient, and KER column j is vector j across all K(k).
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn mc03nd_clean(p: &mut Problem) {
    let dp1 = p.ints[2].max(0) as usize + 1;
    if p.mats.len() <= dp1 {
        return;
    }
    let first_sign = |v: &[f64]| {
        let big = v.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        v.iter().find(|x| x.abs() > 1e-8 * big).map_or(1.0, |x| x.signum())
    };
    let ns = &mut p.mats[dp1];
    for j in 0..ns.ncols() {
        let s = first_sign(&(0..ns.nrows()).map(|i| ns[(i, j)]).collect::<Vec<_>>());
        for i in 0..ns.nrows() {
            ns[(i, j)] *= s;
        }
    }
    let kers = &mut p.mats[dp1 + 1..];
    let nk = kers.first().map_or(0, |k| k.ncols());
    for j in 0..nk {
        let v: Vec<f64> = kers.iter().flat_map(|k| (0..k.nrows()).map(move |i| k[(i, j)])).collect();
        let s = first_sign(&v);
        for k in kers.iter_mut() {
            for i in 0..k.nrows() {
                k[(i, j)] *= s;
            }
        }
    }
}

fn mc03nd_rust(p: &mut Problem) -> Status {
    let (mp, np) = (p.ints[0] as usize, p.ints[1] as usize);
    let refs: Vec<_> = p.mats.iter().map(|m| m.as_ref()).collect();
    let r = mc03nd(mp, np, &refs, 0.0);
    if let Ok(o) = &r {
        p.ints.push(o.dk as i32);
        p.ints.extend(o.gam.iter().map(|&g| g as i32));
        p.mats.push(o.nullsp.clone());
        p.mats.extend(o.ker.iter().cloned());
    }
    Status::from_result(&r)
}

fn mc03nd_fortran(p: &mut Problem) -> Status {
    let (mp, np, dp) = (p.ints[0] as usize, p.ints[1] as usize, p.ints[2]);
    let dpu = dp.max(0) as usize;
    let (l1, l2) = (mp.max(1), np.max(1));
    let mut pb = vec![0.0; l1 * l2 * (dpu + 1)];
    for (k, c) in p.mats.iter().enumerate() {
        for j in 0..np {
            for i in 0..mp {
                pb[i + j * l1 + k * l1 * l2] = c[(i, j)];
            }
        }
    }
    let m = dpu * mp;
    let nn = m.saturating_sub(mp) + np;
    let nmax = (m + 1) * np.max(1);
    let mut nullsp = vec![0.0; l2 * nmax];
    let mut ker = vec![0.0; l2 * nmax * (m + 1)];
    let mut gam = vec![0i32; m + 2];
    let mut iwork = vec![0i32; m + 2 * nn.max(m + 1) + nn + 4];
    let mut ldwork = dim(nn * (m * nn + 2 * (m + nn)) + 4);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut mpi, mut npi, mut dpi, mut ldp1, mut ldp2) = (dim(mp), dim(np), dp, dim(l1), dim(l2));
    let (mut dk, mut ldnull, mut ldk1, mut ldk2, mut tol, mut info) = (0, dim(l2), dim(l2), dim(nmax), 0.0, 0);
    unsafe {
        ffi::mc03nd_(
            &mut mpi,
            &mut npi,
            &mut dpi,
            pb.as_mut_ptr(),
            &mut ldp1,
            &mut ldp2,
            &mut dk,
            gam.as_mut_ptr(),
            nullsp.as_mut_ptr(),
            &mut ldnull,
            ker.as_mut_ptr(),
            &mut ldk1,
            &mut ldk2,
            &mut tol,
            iwork.as_mut_ptr(),
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
        );
    }
    if info == 0 {
        p.ints.push(dk);
        let nb = (dk + 1).max(0) as usize;
        let g: Vec<usize> = gam[..nb].iter().map(|&v| v as usize).collect();
        p.ints.extend(&gam[..nb]);
        let ncv: usize = g.iter().enumerate().map(|(i, &v)| (i + 1) * v).sum();
        let nk: usize = g.iter().sum();
        p.mats.push(Mat::from_fn(np, ncv, |i, j| nullsp[i + j * l2]));
        for k in 0..nb {
            p.mats.push(Mat::from_fn(np, nk, |i, j| ker[i + j * l2 + k * l2 * nmax]));
        }
    }
    Status::from_info(info)
}

// ---------------------------------------------------------------- MD03BB
// ints: [cond, rank, ipvt...]; mats: [r, diag, qtb, x, rx]; scalars: [delta, par]

const MD03BB_COND: [u8; 3] = [b'E', b'N', b'U'];

fn md03bb_make(n: usize, rng: &mut SmallRng) -> Problem {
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
        mats: vec![r, diag, qtb, Mat::zeros(n, 1), Mat::zeros(n, 1)],
        scalars: vec![rng.random_range(0.01..1.0), rng.random_range(0.0..0.5)],
        ints,
    }
}

fn md03bb_bad_delta() -> Problem {
    let mut p = md03bb_make(3, &mut crate::rng(1));
    p.scalars[0] = 0.0;
    p
}

fn md03bb_rust(p: &mut Problem) -> Status {
    let [r, diag, qtb, x, rx] = &mut p.mats[..] else { unreachable!() };
    let n = r.nrows();
    let cond = match p.ints[0] {
        0 => RankCond::Estimate,
        1 => RankCond::ZeroDiagonal,
        _ => RankCond::Use(p.ints[1] as usize),
    };
    let ipvt: Vec<usize> = p.ints[2..2 + n].iter().map(|&v| v as usize).collect();
    let res = md03bb(cond, r.as_mut(), &ipvt, &colv(diag), &colv(qtb), p.scalars[0], p.scalars[1], 0.0);
    if let Ok(o) = &res {
        *x = col(&o.x);
        *rx = col(&o.rx);
        p.scalars[1] = o.par;
        p.ints[1] = o.rank as i32;
    }
    Status::from_result(&res)
}

fn md03bb_fortran(p: &mut Problem) -> Status {
    let [r, diag, qtb, x, rx] = &mut p.mats[..] else { unreachable!() };
    let n = r.nrows();
    let mut ipvt: Vec<i32> = p.ints[2..2 + n].iter().map(|&v| v + 1).collect();
    ipvt.push(0);
    let mut ldwork = dim((4 * n).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut rm = padded(r);
    let (mut dg, mut qb) = (colv(diag), colv(qtb));
    dg.push(1.0);
    qb.push(0.0);
    let (mut xv, mut rxv) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let mut ipar = [0i32];
    let (mut nn, mut lipar, mut ldr, mut info) = (dim(n), 1, ld(&rm), 0);
    let mut ranks = [p.ints[1]];
    let (mut delta, mut par, mut tol) = (p.scalars[0], p.scalars[1], 0.0);
    unsafe {
        ffi::md03bb_(
            &MD03BB_COND[p.ints[0] as usize],
            &mut nn,
            ipar.as_mut_ptr(),
            &mut lipar,
            rm.as_ptr_mut(),
            &mut ldr,
            ipvt.as_mut_ptr(),
            dg.as_mut_ptr(),
            qb.as_mut_ptr(),
            &mut delta,
            &mut par,
            ranks.as_mut_ptr(),
            xv.as_mut_ptr(),
            rxv.as_mut_ptr(),
            &mut tol,
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
            1,
        );
    }
    if info == 0 {
        *r = rm.submatrix(0, 0, n, n).to_owned();
        *x = col(&xv[..n]);
        *rx = col(&rxv[..n]);
        p.scalars[1] = par;
        p.ints[1] = ranks[0];
    }
    Status::from_info(info)
}

// ---------------------------------------------------------------- NF01BB / NF01BF
// ints: [iflag, l, m, n, nn, nsmp | nfevl, dwork1, ldj, ipar(1:5)];
// mats: [x, u, y, e, j, jte]

fn nf01bb_make(n: usize, rng: &mut SmallRng) -> Problem {
    // NSMP >= 1: with NSMP = 0 the Fortran NF01BB passes LDY = NSMP = 0 to NF01AD,
    // which rejects it, while the documented NFUN = 0 is a valid empty problem.
    let nsmp = n.clamp(1, 20);
    let l = rng.random_range(1..3usize);
    let m = rng.random_range(0..3usize);
    let nord = rng.random_range(0..4usize);
    let nn = rng.random_range(0..4usize);
    let bsn = nn * (l + 2) + 1;
    let lths = nord * (m + l + 1) + l * m;
    let lx = bsn * l + lths;
    let iflag = rng.random_range(1..4);
    let x = random_mat(rng, lx, 1);
    let u = random_mat(rng, nsmp, m);
    let y = random_mat(rng, nsmp, l);
    let e = random_mat(rng, nsmp * l, 1);
    Problem {
        mats: vec![x, u, y, e, Mat::zeros(nsmp * l, bsn + lths), Mat::zeros(lx, 1)],
        ints: vec![iflag, l as i32, m as i32, nord as i32, nn as i32, nsmp as i32],
        ..Default::default()
    }
}

/// Fortran IPAR(1:7) = (ST, L, -, BSN, M, N, NN) as IB03AD/IB03BD set it.
fn wiener_ipar(p: &Problem) -> [usize; 7] {
    let [_, l, m, n, nn, _] = [0, 1, 2, 3, 4, 5].map(|k| p.ints[k] as usize);
    [n * (m + l + 1) + l * m, l, 0, nn * (l + 2) + 1, m, n, nn]
}

fn nf01b_rust(p: &mut Problem, bb: bool) -> Status {
    let iflag = p.ints[0];
    let ipar = wiener_ipar(p);
    let nfun = p.ints[5] as usize * ipar[1];
    let x = colv(&p.mats[0]);
    let mut e = colv(&p.mats[3]);
    let [_, u, y, _, j, jte] = &mut p.mats[..] else { unreachable!() };
    let (mut nfevl, mut dwork1, mut ldj, mut ip) = (0usize, 0usize, 0usize, [0usize; 5]);
    let st = if bb {
        let r = nf01bb(iflag, nfun, &ipar, u.as_ref(), y.as_ref(), &x, &mut e, j.as_mut());
        match &r {
            Ok(Nf01bbOut::Errors { dwork1: d }) => dwork1 = *d,
            Ok(Nf01bbOut::Jacobian { nfevl: f, jte: v, dwork1: d }) => {
                (nfevl, dwork1) = (*f, *d);
                *jte = col(v);
            }
            Ok(Nf01bbOut::Sizes { ldj: l, ipar: q }) => (ldj, ip) = (*l, *q),
            _ => {}
        }
        Status::from_result(&r)
    } else {
        let r = nf01bf(iflag, nfun, x.len(), &ipar, u.as_ref(), y.as_ref(), &x, &mut e, j.as_mut());
        match &r {
            Ok(Nf01bfOut::Errors { dwork1: d }) => dwork1 = *d,
            Ok(Nf01bfOut::Jacobian { nfevl: f, dwork1: d }) => (nfevl, dwork1) = (*f, *d),
            Ok(Nf01bfOut::Sizes { ldj: l, ipar: q }) => (ldj, ip) = (*l, *q),
            _ => {}
        }
        Status::from_result(&r)
    };
    p.mats[3] = col(&e);
    p.ints.extend([nfevl as i32, dwork1 as i32, ldj as i32]);
    p.ints.extend(ip.map(|v| v as i32));
    st
}

fn nf01b_fortran(p: &mut Problem, bb: bool) -> Status {
    let mut iflag = p.ints[0];
    let ipar7 = wiener_ipar(p);
    let mut ipar: Vec<i32> = ipar7.iter().map(|&v| v as i32).collect();
    ipar.push(0);
    let mut lipar = 7;
    let (l, m, n, nnn) = (ipar7[1], ipar7[4], ipar7[5], ipar7[6]);
    let nsmp = p.ints[5] as usize;
    let mut nfun = dim(nsmp * l);
    let [x, u, y, e, j, jte] = &mut p.mats[..] else { unreachable!() };
    let mut lx = dim(x.nrows());
    let mut xv = colv(x);
    xv.push(0.0);
    let mut um = padded(u);
    let mut ldu = ld(&um);
    let mut ym = padded(y);
    let mut ldy = ld(&ym);
    let mut ev = colv(e);
    ev.push(0.0);
    let mut jm = padded(j);
    let mut ldj = ld(&jm);
    let mut jtev = vec![0.0; jte.nrows() + 1];
    let jw = (n * (n + l)).max(n + m + l);
    let mut ldwork = dim(2 * nsmp * l + (2 * nnn).max((n + l) * (n + m) + 2 * n + jw) + 10);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut nfevl, mut info) = (0, 0);
    unsafe {
        if bb {
            ffi::nf01bb_(&mut iflag, &mut nfun, &mut lx, ipar.as_mut_ptr(), &mut lipar, um.as_ptr_mut(), &mut ldu, ym.as_ptr_mut(), &mut ldy, xv.as_mut_ptr(), &mut nfevl, ev.as_mut_ptr(), jm.as_ptr_mut(), &mut ldj, jtev.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info);
        } else {
            ffi::nf01bf_(&mut iflag, &mut nfun, &mut lx, ipar.as_mut_ptr(), &mut lipar, um.as_ptr_mut(), &mut ldu, ym.as_ptr_mut(), &mut ldy, xv.as_mut_ptr(), &mut nfevl, ev.as_mut_ptr(), jm.as_ptr_mut(), &mut ldj, dwork.as_mut_ptr(), &mut ldwork, &mut info);
        }
    }
    let (mut dwork1, mut ldj_out, mut ip) = (0, 0, [0i32; 5]);
    match p.ints[0] {
        1 => {
            *e = col(&ev[..e.nrows()]);
            dwork1 = dwork[0] as i32;
        }
        2 => {
            *j = jm.submatrix(0, 0, j.nrows(), j.ncols()).to_owned();
            if bb {
                *jte = col(&jtev[..jte.nrows()]);
            }
            dwork1 = dwork[0] as i32;
        }
        _ => {
            ldj_out = ldj;
            ip.copy_from_slice(&ipar[..5]);
            nfevl = 0;
        }
    }
    if p.ints[0] != 2 {
        nfevl = 0;
    }
    p.ints.extend([nfevl, dwork1, ldj_out]);
    p.ints.extend(ip);
    Status::from_info(info)
}

fn nf01bb_rust(p: &mut Problem) -> Status {
    nf01b_rust(p, true)
}

fn nf01bb_fortran(p: &mut Problem) -> Status {
    nf01b_fortran(p, true)
}

fn nf01bf_rust(p: &mut Problem) -> Status {
    nf01b_rust(p, false)
}

fn nf01bf_fortran(p: &mut Problem) -> Status {
    nf01b_fortran(p, false)
}

// ---------------------------------------------------------------- NF01BQ
// ints: [cond, st, bn, bsn, ipvt(n), ranks...]; mats: [r, diag, qtb, x, sdiag, z, s]

const NF01BQ_COND: [(Nf01brCond, u8); 3] = [(Nf01brCond::Estimate, b'E'), (Nf01brCond::ZeroDiag, b'N'), (Nf01brCond::Use, b'U')];

fn nf01bq_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (bn, bsn, st) = if n == 0 {
        (0, 0, 0)
    } else {
        (rng.random_range(0..4usize), rng.random_range(0..4usize), rng.random_range(0..4usize))
    };
    let nths = bn * bsn;
    let nt = nths + st;
    let full = bn <= 1 || bsn == 0;
    let nc = if full { nt } else { bsn + st };
    let cond = rng.random_range(0..3);
    let mut r = random_mat(rng, nt, nc);
    let diag_pos = |i: usize| -> usize { if full { i } else if i >= nths { bsn + i - nths } else { i % bsn } };
    for i in 0..nt {
        r[(i, diag_pos(i))] = 1.0 + rng.random_range(0.0..1.0);
    }
    let mut perm: Vec<i32> = (0..nt as i32).collect();
    for i in (1..nt).rev() {
        perm.swap(i, rng.random_range(0..=i));
    }
    // Some zero entries of D exercise the skipped eliminations.
    let diag = Mat::from_fn(nt, 1, |_, _| if rng.random_range(0..4) == 0 { 0.0 } else { rng.random_range(0.5..2.0) });
    let qtb = random_mat(rng, nt, 1);
    let mut ints = vec![cond, st as i32, bn as i32, bsn as i32];
    ints.extend(perm);
    for k in 0..nf01br_nranks(st, bn, bsn) {
        let ord = if full { nt } else if k == bn { st } else { bsn };
        ints.push(ord as i32 - rng.random_range(0..2).min(ord as i32));
    }
    let z = |r| Mat::<f64>::zeros(r, 1);
    let s = Mat::zeros(if full { 0 } else { st }, if full { 0 } else { nths });
    Problem { mats: vec![r, diag, qtb, z(nt), z(nt), z(nt), s], ints, ..Default::default() }
}

fn nf01bq_bad_cond() -> Problem {
    let mut p = nf01bq_make(3, &mut crate::rng(2));
    p.ints[0] = 3;
    p
}

fn nf01bq_rust(p: &mut Problem) -> Status {
    let Some(&(cond, _)) = NF01BQ_COND.get(p.ints[0] as usize) else {
        return Status::IllegalArgument;
    };
    let (st, bn, bsn) = (p.ints[1] as usize, p.ints[2] as usize, p.ints[3] as usize);
    let nt = bn * bsn + st;
    let ipvt: Vec<usize> = p.ints[4..4 + nt].iter().map(|&v| v as usize).collect();
    let mut ranks: Vec<usize> = p.ints[4 + nt..].iter().map(|&v| v as usize).collect();
    let [r, diag, qtb, x, sd, z, s] = &mut p.mats[..] else { unreachable!() };
    let res = nf01bq(cond, st, bn, bsn, r.as_mut(), &ipvt, &colv(diag), &colv(qtb), &mut ranks, 0.0);
    if let Ok(o) = &res {
        *x = col(&o.x);
        *sd = col(&o.sdiag);
        *z = col(&o.z);
        *s = o.s.clone();
        for (k, v) in ranks.iter().enumerate() {
            p.ints[4 + nt + k] = *v as i32;
        }
    }
    Status::from_result(&res)
}

fn nf01bq_fortran(p: &mut Problem) -> Status {
    let cc = NF01BQ_COND.get(p.ints[0] as usize).map_or(b'X', |c| c.1);
    let (st, bn, bsn) = (p.ints[1] as usize, p.ints[2] as usize, p.ints[3] as usize);
    let nt = bn * bsn + st;
    let nths = bn * bsn;
    let full = bn <= 1 || bsn == 0;
    let mut ipar = [st as i32, bn as i32, bsn as i32, bsn as i32];
    let mut lipar = 4;
    let mut ipvt: Vec<i32> = p.ints[4..4 + nt].iter().map(|&v| v + 1).collect();
    ipvt.push(0);
    let mut ranks: Vec<i32> = p.ints[4 + nt..].to_vec();
    ranks.push(0);
    let [r, diag, qtb, x, sd, z, s] = &mut p.mats[..] else { unreachable!() };
    let mut rm = padded(r);
    let mut ldr = ld(&rm);
    let (mut dg, mut qb) = (colv(diag), colv(qtb));
    dg.push(0.0);
    qb.push(0.0);
    let mut xv = vec![0.0; nt + 1];
    let mut ldwork = dim(st * nths + 4 * nt + 2 * bsn.max(st) + 8);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut n, mut tol, mut info) = (dim(nt), 0.0, 0);
    unsafe {
        ffi::nf01bq_(&cc, &mut n, ipar.as_mut_ptr(), &mut lipar, rm.as_ptr_mut(), &mut ldr, ipvt.as_mut_ptr(), dg.as_mut_ptr(), qb.as_mut_ptr(), ranks.as_mut_ptr(), xv.as_mut_ptr(), &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    if info == 0 && nt > 0 {
        *r = rm.submatrix(0, 0, r.nrows(), r.ncols()).to_owned();
        *x = col(&xv[..nt]);
        *sd = col(&dwork[..nt]);
        *z = col(&dwork[nt..2 * nt]);
        if !full {
            *s = Mat::from_fn(st, nths, |i, j| dwork[2 * nt + i + j * st]);
        }
        for k in 0..ranks.len() - 1 {
            p.ints[4 + nt + k] = ranks[k];
        }
    }
    Status::from_info(info)
}
