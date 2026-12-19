//! Comparison cases for port group p19 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab13::{ab13ax, ab13bd, Ab13bdJobn};
use rlicot::n::nf01::{nf01bp, nf01br_nranks, Nf01brCond};

/// Purpose: The comparison cases of group p19.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "ab13ax", sizes: SIZES, make: ab13ax_make, rust: ab13ax_rust, fortran: ab13ax_fortran, tol_k: 2000.0, ..Case::DEFAULT },
    Case { name: "ab13bd", sizes: SIZES, make: ab13bd_make, rust: ab13bd_rust, fortran: ab13bd_fortran, clean: ab13bd_clean, illegal: &[ab13bd_bad_jobn], tol_k: 2000.0, ..Case::DEFAULT },
    Case { name: "nf01bp", sizes: SIZES, make: nf01bp_make, rust: nf01bp_rust, fortran: nf01bp_fortran, illegal: &[nf01bp_bad_delta], tol_k: 2000.0, ..Case::DEFAULT },
];

const SIZES: &[usize] = &[4, 8, 16];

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

// ---------------------------------------------------------------- AB13AX
// mats = [A, B, C, HSV]; scalars = [norm]; ints = [dico].

fn ab13ax_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(1..=3usize), rng.random_range(1..=3usize));
    let dico = rng.random_range(0..2);
    // Stable real Schur form: triangular with a leading standardized 2-by-2 block.
    let mut a = random_mat(rng, n, n);
    for j in 0..n {
        for i in j + 1..n {
            a[(i, j)] = 0.0;
        }
        a[(j, j)] = if dico == 0 { -rng.random_range(0.2..2.0) } else { rng.random_range(-0.9..0.9) };
    }
    if n >= 2 {
        a[(1, 1)] = a[(0, 0)];
        a[(0, 1)] = rng.random_range(0.1..0.5);
        a[(1, 0)] = -rng.random_range(0.1..0.5);
    }
    let mats = vec![a, random_mat(rng, n, m), random_mat(rng, p, n), Mat::zeros(n, 1)];
    Problem { mats, scalars: vec![0.0], ints: vec![dico] }
}

fn ab13ax_rust(pr: &mut Problem) -> Status {
    let dico = pick(&DICO, pr.ints[0]).0;
    let r = ab13ax(dico, pr.mats[0].as_ref(), pr.mats[1].as_ref(), pr.mats[2].as_ref());
    if let Ok(o) = &r {
        pr.scalars[0] = o.norm;
        pr.mats[3] = col(&o.hsv);
    }
    Status::from_result(&r)
}

fn ab13ax_fortran(pr: &mut Problem) -> Status {
    let dico = pick(&DICO, pr.ints[0]).1;
    let [a, b, c, h] = &mut pr.mats[..] else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut p) = (dim(nn), dim(mm), dim(pp));
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(b), ld(c));
    let mut ldwork = dim(nn * (nn.max(mm).max(pp) + 5) + nn * (nn + 1) / 2 + 100);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut hsv = vec![0.0; nn.max(1)];
    let mut info = 0;
    let v = unsafe {
        ffi::ab13ax_(&dico, &mut n, &mut m, &mut p, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, hsv.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1)
    };
    if info == 0 {
        pr.scalars[0] = v;
        *h = col(&hsv[..nn]);
    }
    Status::from_info(info)
}

// ---------------------------------------------------------------- AB13BD
// mats = [A, B, C, D]; scalars = [norm, tol]; ints = [dico, jobn] + [nq, iwarn].

const JOBN: [(Ab13bdJobn, u8); 2] = [(Ab13bdJobn::H2, b'H'), (Ab13bdJobn::L2, b'L')];

fn ab13bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(1..=3usize), rng.random_range(1..=3usize));
    let dico = rng.random_range(0..2);
    let jobn = rng.random_range(0..2);
    let mut a = random_mat(rng, n, n);
    // Shift so that some systems are stable (H2 succeeds) and some are not.
    let shift = if rng.random_range(0..2) == 0 { if dico == 0 { -2.0 } else { 0.0 } } else { 0.0 };
    for i in 0..n {
        a[(i, i)] += shift;
        if dico == 1 {
            a[(i, i)] *= 0.5 + rng.random_range(0.0..1.5) * (1 - (shift != 0.0) as i32) as f64;
        }
    }
    if dico == 1 && rng.random_range(0..2) == 0 {
        // Scale into the unit disc.
        for v in a.as_mut().col_iter_mut() {
            for x in v.iter_mut() {
                *x *= 0.2;
            }
        }
    }
    let d = if dico == 0 { Mat::zeros(p, m) } else { random_mat(rng, p, m) };
    let mats = vec![a, random_mat(rng, n, m), random_mat(rng, p, n), d];
    Problem { mats, scalars: vec![0.0, 0.0], ints: vec![dico, jobn] }
}

fn ab13bd_rust(pr: &mut Problem) -> Status {
    let dico = pick(&DICO, pr.ints[0]).0;
    let Some(&(jobn, _)) = JOBN.get(pr.ints[1] as usize) else { return Status::IllegalArgument };
    let tol = pr.scalars[1];
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let r = ab13bd(dico, jobn, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), tol);
    if let Ok(o) = &r {
        pr.scalars[0] = o.norm;
        pr.ints.extend([o.nq as i32, o.iwarn as i32]);
    }
    Status::from_result(&r)
}

fn ab13bd_fortran(pr: &mut Problem) -> Status {
    let dico = pick(&DICO, pr.ints[0]).1;
    let jobn = JOBN.get(pr.ints[1] as usize).map_or(b'X', |j| j.1);
    let mut tol = pr.scalars[1];
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut p) = (dim(nn), dim(mm), dim(pp));
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let mut ldwork = dim(mm * (nn + mm) + nn * (nn + 5) + mm * (mm + 2) + 4 * pp + nn * (nn.max(pp) + 4) + 100);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut nq, mut iwarn, mut info) = (0, 0, 0);
    let v = unsafe {
        ffi::ab13bd_(&dico, &jobn, &mut n, &mut m, &mut p, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut nq, &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1)
    };
    if info == 0 {
        pr.scalars[0] = v;
        pr.ints.extend([nq, iwarn]);
    }
    Status::from_info(info)
}

/// Purpose: Compare only the norm, NQ and (up to order 5) IWARN.
/// Rationale: The returned Q realization depends on the orthogonal basis TB01LD picks, which
/// differs between the implementations from moderate orders on (see sb08_clean in p14.rs);
/// the norm itself is basis independent.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn ab13bd_clean(pr: &mut Problem) {
    let n = pr.mats[0].nrows();
    pr.mats.clear();
    if n > 5 && pr.ints.len() == 4 {
        pr.ints[3] = 0;
    }
}

/// JOBN outside {H, L}: Rust adapter rejects, Fortran INFO = -2.
fn ab13bd_bad_jobn() -> Problem {
    let mut p = ab13bd_make(3, &mut crate::rng(5));
    p.ints[1] = 2;
    p
}

// ---------------------------------------------------------------- NF01BP
// mats = [R, diag, qtb, x, rx, sdiag, s]; scalars = [delta, par]; ints = [cond, st, bn, bsn, ipvt.., ranks..].

const NF01BP_COND: [(Nf01brCond, u8); 3] = [(Nf01brCond::Estimate, b'E'), (Nf01brCond::ZeroDiag, b'N'), (Nf01brCond::Use, b'U')];

fn nf01bp_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (bn, bsn, st) = (rng.random_range(0..=n.min(4)), rng.random_range(0..4usize), rng.random_range(0..4usize));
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
    let diag = Mat::from_fn(nt, 1, |_, _| rng.random_range(0.5..2.0));
    let qtb = random_mat(rng, nt, 1);
    let mut ints = vec![cond, st as i32, bn as i32, bsn as i32];
    ints.extend(perm);
    for k in 0..nf01br_nranks(st, bn, bsn) {
        let ord = if full { nt } else if k == bn { st } else { bsn };
        ints.push(ord as i32 - rng.random_range(0..2).min(ord as i32));
    }
    let z = |r| Mat::<f64>::zeros(r, 1);
    let s = Mat::zeros(if full { 0 } else { st }, if full { 0 } else { nths });
    // Small DELTA forces the LM iteration; large DELTA accepts the Gauss-Newton step.
    let delta = if rng.random_range(0..3) == 0 { 100.0 } else { rng.random_range(0.01..1.0) };
    let par = if rng.random_range(0..2) == 0 { 0.0 } else { rng.random_range(0.0..1.0) };
    Problem { mats: vec![r, diag, qtb, z(nt), z(nt), z(nt), s], scalars: vec![delta, par], ints }
}

fn nf01bp_bad_delta() -> Problem {
    let mut p = nf01bp_make(4, &mut crate::rng(2));
    p.scalars[0] = 0.0;
    p
}

fn nf01bp_rust(p: &mut Problem) -> Status {
    let Some(&(cond, _)) = NF01BP_COND.get(p.ints[0] as usize) else { return Status::IllegalArgument };
    let (st, bn, bsn) = (p.ints[1] as usize, p.ints[2] as usize, p.ints[3] as usize);
    let nt = bn * bsn + st;
    let ipvt: Vec<usize> = p.ints[4..4 + nt].iter().map(|&v| v as usize).collect();
    let mut ranks: Vec<usize> = p.ints[4 + nt..].iter().map(|&v| v as usize).collect();
    let (delta, par) = (p.scalars[0], p.scalars[1]);
    let [r, diag, qtb, x, rx, sd, s] = &mut p.mats[..] else { unreachable!() };
    let res = nf01bp(cond, st, bn, bsn, r.as_mut(), &ipvt, &colv(diag), &colv(qtb), delta, par, &mut ranks, 0.0);
    if let Ok(o) = &res {
        *x = col(&o.x);
        *rx = col(&o.rx);
        *sd = col(&o.sdiag);
        if s.nrows() * s.ncols() > 0 {
            *s = o.s.clone();
        }
        p.scalars[1] = o.par;
        for (k, v) in ranks.iter().enumerate() {
            p.ints[4 + nt + k] = *v as i32;
        }
    }
    Status::from_result(&res)
}

fn nf01bp_fortran(p: &mut Problem) -> Status {
    let cc = NF01BP_COND.get(p.ints[0] as usize).map_or(b'X', |c| c.1);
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
    let (mut delta, mut par) = (p.scalars[0], p.scalars[1]);
    let [r, diag, qtb, x, rx, sd, s] = &mut p.mats[..] else { unreachable!() };
    let mut rm = padded(r);
    let mut ldr = ld(&rm);
    let (mut dg, mut qb) = (colv(diag), colv(qtb));
    dg.push(0.0);
    qb.push(0.0);
    let mut xv = vec![0.0; nt + 1];
    let mut rxv = vec![0.0; nt + 1];
    let mut ldwork = dim(st * nths + 4 * nt + 2 * bsn.max(st) + 8);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut n, mut tol, mut info) = (dim(nt), 0.0, 0);
    unsafe {
        ffi::nf01bp_(&cc, &mut n, ipar.as_mut_ptr(), &mut lipar, rm.as_ptr_mut(), &mut ldr, ipvt.as_mut_ptr(), dg.as_mut_ptr(), qb.as_mut_ptr(), &mut delta, &mut par, ranks.as_mut_ptr(), xv.as_mut_ptr(), rxv.as_mut_ptr(), &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    if info == 0 {
        p.scalars[1] = par;
        if nt > 0 {
            *r = rm.submatrix(0, 0, r.nrows(), r.ncols()).to_owned();
            *x = col(&xv[..nt]);
            *rx = col(&rxv[..nt]);
            *sd = col(&dwork[..nt]);
            if !full {
                *s = Mat::from_fn(st, nths, |i, j| dwork[nt + i + j * st]);
            }
            for k in 0..ranks.len() - 1 {
                p.ints[4 + nt + k] = ranks[k];
            }
        }
    }
    Status::from_info(info)
}
