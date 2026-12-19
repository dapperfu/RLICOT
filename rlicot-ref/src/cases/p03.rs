//! Comparison cases for port group p03 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab01::{ab01nd, Ab01mdJobz};
use rlicot::n::nf01::{nf01bd, nf01br, nf01br_nranks, Nf01brCond};
use rlicot::s::sb01::{sb01bd, sb01dd, sb01fy};

/// Purpose: Comparison cases for NF01BD, NF01BR, SB01BD, SB01DD and SB01FY.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    // NF01BD: dy/dtheta is a forward difference with step sqrt(eps)*|x|, so a
    // one-ulp difference in the simulated output becomes ~1e-8 relative in J;
    // the bound is widened accordingly.
    Case {
        name: "nf01bd",
        tol_k: 1e10,
        make: nf01bd_make,
        illegal: &[nf01bd_bad_x],
        rust: nf01bd_rust,
        fortran: nf01bd_fortran,
        ..Case::DEFAULT
    },
    Case {
        name: "nf01br",
        tol_k: 64.0,
        make: nf01br_make,
        illegal: &[nf01br_bad_n],
        rust: nf01br_rust,
        fortran: nf01br_fortran,
        ..Case::DEFAULT
    },
    // Pole assignment is ill-conditioned in general; the problems are capped
    // at order 6 and the bound is wide.
    Case {
        name: "sb01bd",
        tol_k: 1e6,
        make: sb01bd_make,
        illegal: &[sb01bd_bad_alpha],
        rust: sb01bd_rust,
        fortran: sb01bd_fortran,
        clean: sb01bd_clean,
        ..Case::DEFAULT
    },
    Case {
        name: "sb01dd",
        tol_k: 1e6,
        make: sb01dd_make,
        illegal: &[sb01dd_bad_nblk],
        rust: sb01dd_rust,
        fortran: sb01dd_fortran,
        ..Case::DEFAULT
    },
    Case {
        name: "sb01fy",
        sizes: SCALAR_SIZES,
        tol_k: 64.0,
        make: sb01fy_make,
        rust: sb01fy_rust,
        fortran: sb01fy_fortran,
        ..Case::DEFAULT
    },
];

fn col(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

fn colv(m: &Mat<f64>) -> Vec<f64> {
    (0..m.nrows()).map(|i| m[(i, 0)]).collect()
}

// ---------------------------------------------------------------- NF01BD
// ints: [n, nn, l, cjte]; mats: [x, u, e, j, jte]

fn nf01bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let nsmp = n.min(20);
    let l = rng.random_range(0..3usize);
    let m = rng.random_range(0..3usize);
    let nord = rng.random_range(0..4usize);
    let nn = rng.random_range(0..4usize);
    let lpar = (nn * (l + 2) + 1) * l + nord * (m + l + 1) + l * m;
    let x = random_mat(rng, lpar, 1);
    let u = random_mat(rng, nsmp, m);
    let e = random_mat(rng, nsmp * l, 1);
    let cjte = rng.random_range(0..2);
    let ncol = nn * (l + 2) + 1 + nord * (m + l + 1) + l * m;
    Problem {
        mats: vec![x, u, e, Mat::zeros(nsmp * l, ncol), Mat::zeros(lpar, 1)],
        ints: vec![nord as i32, nn as i32, l as i32, cjte],
        ..Default::default()
    }
}

fn nf01bd_bad_x() -> Problem {
    // N = NN = L = M = 1 needs LPAR = 8 parameters; give 7.
    let (nsmp, ncol) = (2, 8 - 4 + 4);
    Problem {
        mats: vec![Mat::zeros(7, 1), Mat::zeros(nsmp, 1), Mat::zeros(nsmp, 1), Mat::zeros(nsmp, ncol), Mat::zeros(8, 1)],
        ints: vec![1, 1, 1, 0],
        ..Default::default()
    }
}

fn nf01bd_rust(p: &mut Problem) -> Status {
    let (nord, nn, l, cjte) = (p.ints[0] as usize, p.ints[1] as usize, p.ints[2] as usize, p.ints[3] == 1);
    let x = colv(&p.mats[0]);
    let e = colv(&p.mats[2]);
    let r = nf01bd(nord, nn, l, &x, p.mats[1].as_ref(), if cjte { Some(&e) } else { None });
    if let Ok(o) = &r {
        p.mats[3] = o.j.clone();
        if let Some(jte) = &o.jte {
            p.mats[4] = col(jte);
        }
    }
    Status::from_result(&r)
}

fn nf01bd_fortran(p: &mut Problem) -> Status {
    let (nord, nn, l, cjte) = (p.ints[0], p.ints[1], p.ints[2], p.ints[3] == 1);
    let [x, u, e, j, jte] = &mut p.mats[..] else { unreachable!() };
    let (mut nsmp, mut m, mut l) = (dim(u.nrows()), dim(u.ncols()), l);
    let mut ipar = [nord, nn];
    let mut lipar = 2;
    let mut lx = dim(x.nrows());
    let mut ldu = ld(u).max(dim(u.nrows().max(1)));
        let (n, nnu, lu, mu) = (nord as usize, nn as usize, l as usize, m as usize);
    let jw = (n * (n + lu)).max(n + mu + lu);
    let mut ldwork = dim(2 * u.nrows() * lu + (2 * nnu).max((n + lu) * (n + mu) + 2 * n + jw) + 10);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut xv = colv(x);
    xv.push(0.0);
    let mut jm = Mat::<f64>::zeros(j.nrows().max(1), j.ncols().max(1));
    let mut ldj = ld(&jm);
    let mut jtev = vec![0.0; jte.nrows() + 1];
    let mut ev = colv(e);
    ev.push(0.0);
    let mut info = 0;
    let c = if cjte { b"C" } else { b"N" };
    unsafe {
        ffi::nf01bd_(
            c.as_ptr(),
            &mut nsmp,
            &mut m,
            &mut l,
            ipar.as_mut_ptr(),
            &mut lipar,
            xv.as_mut_ptr(),
            &mut lx,
            u.as_ptr_mut(),
            &mut ldu,
            ev.as_mut_ptr(),
            jm.as_ptr_mut(),
            &mut ldj,
            jtev.as_mut_ptr(),
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
            1,
        );
    }
    if info == 0 {
        *j = jm.submatrix(0, 0, j.nrows(), j.ncols()).to_owned();
        if cjte {
            *jte = col(&jtev[..jte.nrows()]);
        }
    }
    Status::from_info(info)
}

// ---------------------------------------------------------------- NF01BR
// ints: [cond, uplo, trans, st, bn, bsn, ranks...]; mats: [r, sdiag, s, b]

fn nf01br_make(n: usize, rng: &mut SmallRng) -> Problem {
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
    let lower = rng.random_range(0..2);
    let trans = rng.random_range(0..2);
    let mut r = random_mat(rng, nt, nc);
    // Diagonals of the blocks away from zero; for COND = 'N' sometimes one exact zero.
    let mut sdiag = random_mat(rng, nt, 1);
    let diag_pos = |i: usize| -> usize { if full || i >= nths { if full { i } else { bsn + i - nths } } else { i % bsn } };
    for i in 0..nt {
        let d = 1.0 + rng.random_range(0.0..1.0);
        r[(i, diag_pos(i))] = d;
        sdiag[(i, 0)] = d;
    }
    if cond == 1 && nt > 0 && rng.random_range(0..3) == 0 {
        let i = rng.random_range(0..nt);
        r[(i, diag_pos(i))] = 0.0;
        sdiag[(i, 0)] = 0.0;
    }
    let s = random_mat(rng, st, nths);
    let b = random_mat(rng, nt, 1);
    let nr = nf01br_nranks(st, bn, bsn);
    let mut ints = vec![cond, lower, trans, st as i32, bn as i32, bsn as i32];
    // Given ranks for COND = 'U': full or one less.
    for k in 0..nr {
        let ord = if !full && k == bn { st } else if full { nt } else { bsn };
        ints.push(ord as i32 - rng.random_range(0..2).min(ord as i32));
    }
    Problem { mats: vec![r, sdiag, s, b], ints, ..Default::default() }
}

fn nf01br_bad_n() -> Problem {
    let mut p = nf01br_make(3, &mut crate::rng(0));
    p.ints[0] = 1;
    p.mats[3] = Mat::zeros(p.mats[3].nrows() + 1, 1);
    p
}

const NF01BR_COND: [(Nf01brCond, u8); 3] = [(Nf01brCond::Estimate, b'E'), (Nf01brCond::ZeroDiag, b'N'), (Nf01brCond::Use, b'U')];
const UPLO: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')];
const TRANS: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];

fn nf01br_rust(p: &mut Problem) -> Status {
    let (cond, _) = pick(&NF01BR_COND, p.ints[0]);
    let (uplo, _) = pick(&UPLO, p.ints[1]);
    let (trans, _) = pick(&TRANS, p.ints[2]);
    let (st, bn, bsn) = (p.ints[3] as usize, p.ints[4] as usize, p.ints[5] as usize);
    let [r, sdiag, s, b] = &mut p.mats[..] else { unreachable!() };
    let sd = colv(sdiag);
    let mut bv = colv(b);
    let mut ranks: Vec<usize> = p.ints[6..].iter().map(|&k| k as usize).collect();
    let res = nf01br(cond, uplo, trans, st, bn, bsn, r.as_ref(), Some(&sd), Some(s.as_ref()), &mut bv, &mut ranks, 0.0);
    if res.is_ok() {
        *b = col(&bv);
        for (k, v) in ranks.iter().enumerate() {
            p.ints[6 + k] = *v as i32;
        }
    }
    Status::from_result(&res)
}

fn nf01br_fortran(p: &mut Problem) -> Status {
    let (_, cc) = pick(&NF01BR_COND, p.ints[0]);
    let (_, uc) = pick(&UPLO, p.ints[1]);
    let (_, tc) = pick(&TRANS, p.ints[2]);
    let mut ipar = [p.ints[3], p.ints[4], p.ints[5], p.ints[5]];
    let mut lipar = 4;
    let [r, sdiag, s, b] = &mut p.mats[..] else { unreachable!() };
    let mut n = dim(b.nrows());
    let mut rm = Mat::<f64>::zeros(r.nrows().max(1), r.ncols().max(1));
    rm.as_mut().submatrix_mut(0, 0, r.nrows(), r.ncols()).copy_from(r.as_ref());
    let mut ldr = ld(&rm);
    let mut sm = Mat::<f64>::zeros(s.nrows().max(1), s.ncols().max(1));
    sm.as_mut().submatrix_mut(0, 0, s.nrows(), s.ncols()).copy_from(s.as_ref());
    let mut lds = ld(&sm);
    let mut sd = colv(sdiag);
    sd.push(0.0);
    let mut bv = colv(b);
    bv.push(0.0);
    let mut ranks: Vec<i32> = p.ints[6..].to_vec();
    ranks.push(0);
    let mut tol = 0.0;
    let mut ldwork = dim(2 * b.nrows().max(1) + 8);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    unsafe {
        ffi::nf01br_(
            &cc,
            &uc,
            &tc,
            &mut n,
            ipar.as_mut_ptr(),
            &mut lipar,
            rm.as_ptr_mut(),
            &mut ldr,
            sd.as_mut_ptr(),
            sm.as_ptr_mut(),
            &mut lds,
            bv.as_mut_ptr(),
            ranks.as_mut_ptr(),
            &mut tol,
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
            1,
            1,
            1,
        );
    }
    if info == 0 {
        *b = col(&bv[..b.nrows()]);
        let k = p.ints.len() - 6;
        p.ints[6..].copy_from_slice(&ranks[..k]);
    }
    Status::from_info(info)
}

// ---------------------------------------------------------------- SB01BD
// ints: [dico, nfp, nap, nup, iwarn]; scalars: [alpha]; mats: [a, b, wr, wi, f, z]

fn poles(rng: &mut SmallRng, np: usize, discr: bool) -> (Vec<f64>, Vec<f64>) {
    let (mut wr, mut wi) = (Vec::new(), Vec::new());
    while wr.len() < np {
        let re = if discr { rng.random_range(-0.8..0.8) } else { rng.random_range(-3.0..-0.5) };
        if wr.len() + 1 < np && rng.random_range(0..2) == 0 {
            let im = rng.random_range(0.1..1.0);
            wr.extend([re, re]);
            wi.extend([im, -im]);
        } else {
            wr.push(re);
            wi.push(0.0);
        }
    }
    (wr, wi)
}

fn sb01bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.min(6);
    let m = if n == 0 { rng.random_range(0..3usize) } else { rng.random_range(1..=n.min(3)) };
    let dico = rng.random_range(0..2);
    // A is given in standardized real Schur form. For a general A the Rust
    // DGEES (DLAHQR path) may return the eigenvalues in another order than
    // the reference LAPACK, and SB01BD's result (even NFP, through the
    // MB03QD counting) depends on that order; a Schur-form A isolates the
    // SB01BD algorithm itself.
    let mut a = random_mat(rng, n, n);
    let mut j = 0;
    while j < n {
        if j + 1 < n && rng.random_range(0..2) == 0 {
            let (d, p, q) = (a[(j, j)], 0.3 + rng.random_range(0.0..1.0), -(0.3 + rng.random_range(0.0..1.0)));
            a[(j + 1, j + 1)] = d;
            a[(j, j + 1)] = p;
            a[(j + 1, j)] = q;
            for i in j + 2..n {
                a[(i, j)] = 0.0;
                a[(i, j + 1)] = 0.0;
            }
            j += 2;
        } else {
            for i in j + 1..n {
                a[(i, j)] = 0.0;
            }
            j += 1;
        }
    }
    let b = random_mat(rng, n, m);
    let np = if n == 0 { 0 } else { rng.random_range(n.saturating_sub(1)..=n) };
    let (wr, wi) = poles(rng, np, dico == 1);
    let alpha = if dico == 1 { rng.random_range(0.0..0.8) } else { rng.random_range(-0.5..0.3) };
    Problem {
        mats: vec![a, b, col(&wr), col(&wi), Mat::zeros(m, n), Mat::zeros(n, n)],
        scalars: vec![alpha],
        ints: vec![dico, 0, 0, 0, 0],
    }
}

fn sb01bd_bad_alpha() -> Problem {
    let mut p = sb01bd_make(3, &mut crate::rng(2));
    p.ints[0] = 1;
    p.scalars[0] = -1.0;
    p
}

/// Purpose: Exclude WR, WI from the comparison.
/// Rationale: SB01BD's final DSWAP(J, WR(IPC+NPC), 1, WR(K+1), 1) (and the K
/// swap before it) may pass overlapping vectors, which Fortran forbids; the
/// reference result then depends on how the linked BLAS DSWAP traverses them
/// (observed: a real pole moved into the leading NAP entries, and duplicated
/// entries). The Rust port swaps element by element as reference BLAS does.
/// The assigned poles are still checked through the Schur form in A.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn sb01bd_clean(p: &mut Problem) {
    p.mats[2].fill(0.0);
    p.mats[3].fill(0.0);
}

const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];

fn sb01bd_rust(p: &mut Problem) -> Status {
    let (dico, _) = pick(&DICO, p.ints[0]);
    let alpha = p.scalars[0];
    let [a, b, wr, wi, f, z] = &mut p.mats[..] else { unreachable!() };
    let mut wrv = colv(wr);
    let mut wiv = colv(wi);
    let r = sb01bd(dico, alpha, a.as_mut(), b.as_ref(), &mut wrv, &mut wiv, 0.0);
    match r {
        Ok(o) => {
            *wr = col(&wrv);
            *wi = col(&wiv);
            *f = o.f;
            *z = o.z;
            p.ints[1..5].copy_from_slice(&[o.nfp as i32, o.nap as i32, o.nup as i32, o.iwarn as i32]);
            if o.info != 0 { Status::Computation(o.info) } else { Status::Ok }
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sb01bd_fortran(p: &mut Problem) -> Status {
    let (_, dc) = pick(&DICO, p.ints[0]);
    let mut alpha = p.scalars[0];
    let [a, b, wr, wi, f, z] = &mut p.mats[..] else { unreachable!() };
    let (nu, mu) = (a.nrows(), b.ncols());
    let (mut n, mut m, mut np) = (dim(nu), dim(mu), dim(wr.nrows()));
    let mut am = Mat::<f64>::zeros(nu.max(1), nu.max(1));
    am.as_mut().submatrix_mut(0, 0, nu, nu).copy_from(a.as_ref());
    let mut bm = Mat::<f64>::zeros(nu.max(1), mu.max(1));
    bm.as_mut().submatrix_mut(0, 0, nu, mu).copy_from(b.as_ref());
    let mut fm = Mat::<f64>::zeros(mu.max(1), nu.max(1));
    let mut zm = Mat::<f64>::zeros(nu.max(1), nu.max(1));
    let (mut lda, mut ldb, mut ldf, mut ldz) = (ld(&am), ld(&bm), ld(&fm), ld(&zm));
    let mut wrv = colv(wr);
    wrv.push(0.0);
    let mut wiv = colv(wi);
    wiv.push(0.0);
    let (mut nfp, mut nap, mut nup, mut iwarn, mut info) = (0, 0, 0, 0, 0);
    let mut tol = 0.0;
    let mut ldwork = dim((5 * mu).max(5 * nu).max(2 * nu + 4 * mu).max(1) + 64 * nu);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::sb01bd_(
            &dc,
            &mut n,
            &mut m,
            &mut np,
            &mut alpha,
            am.as_ptr_mut(),
            &mut lda,
            bm.as_ptr_mut(),
            &mut ldb,
            wrv.as_mut_ptr(),
            wiv.as_mut_ptr(),
            &mut nfp,
            &mut nap,
            &mut nup,
            fm.as_ptr_mut(),
            &mut ldf,
            zm.as_ptr_mut(),
            &mut ldz,
            &mut tol,
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut iwarn,
            &mut info,
            1,
        );
    }
    if info == 0 || info >= 3 {
        *a = am.submatrix(0, 0, nu, nu).to_owned();
        *wr = col(&wrv[..wr.nrows()]);
        *wi = col(&wiv[..wi.nrows()]);
        *f = fm.submatrix(0, 0, mu, nu).to_owned();
        *z = zm.submatrix(0, 0, nu, nu).to_owned();
        p.ints[1..5].copy_from_slice(&[nfp, nap, nup, iwarn]);
    }
    Status::from_info(info)
}

// ---------------------------------------------------------------- SB01DD
// ints: [indcon, count, nblk...]; mats: [a, b, z, wr, wi, y, g]

fn sb01dd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.min(6);
    let m = if n == 0 { rng.random_range(0..3usize) } else { rng.random_range(1..=n.min(3)) };
    let (mut a, mut b, r) = loop {
        let mut a = random_mat(rng, n, n);
        let mut b = random_mat(rng, n, m);
        let r = ab01nd(Ab01mdJobz::Identity, a.as_mut(), b.as_mut(), 0.0).unwrap();
        if r.ncont == n || m == 0 {
            break (a, b, r);
        }
    };
    let (wr, wi) = poles(rng, n, false);
    let y = random_mat(rng, m * n, 1);
    // Entries of A, B outside the staircase form are rounding noise; zero them.
    let mut row0 = 0;
    let mut col0 = 0;
    for (k, &nb) in r.nblk.iter().enumerate() {
        row0 += nb;
        for j in col0..col0 + nb {
            for i in (row0 + r.nblk.get(k + 1).copied().unwrap_or(0))..n {
                a[(i, j)] = 0.0;
            }
        }
        col0 += nb;
    }
    if let Some(&n1) = r.nblk.first() {
        for j in 0..m {
            for i in n1..n {
                b[(i, j)] = 0.0;
            }
        }
    }
    let mut ints = vec![r.indcon as i32, 0];
    ints.extend((0..n.max(1)).map(|k| r.nblk.get(k).copied().unwrap_or(0) as i32));
    let z = if r.z.nrows() == n { r.z.clone() } else { Mat::identity(n, n) };
    Problem { mats: vec![a, b, z, col(&wr), col(&wi), y, Mat::zeros(m, n)], ints, ..Default::default() }
}

fn sb01dd_bad_nblk() -> Problem {
    let mut p = sb01dd_make(4, &mut crate::rng(3));
    p.ints[2] += 1;
    p
}

fn sb01dd_rust(p: &mut Problem) -> Status {
    let indcon = p.ints[0] as usize;
    let nblk: Vec<usize> = p.ints[2..].iter().map(|&k| k as usize).collect();
    let [a, b, z, wr, wi, y, g] = &mut p.mats[..] else { unreachable!() };
    let r = sb01dd(indcon, a.as_mut(), b.as_mut(), &nblk, &colv(wr), &colv(wi), z.as_mut(), &colv(y), 0.0);
    if let Ok(o) = &r {
        *g = o.g.clone();
        p.ints[1] = o.count as i32;
    }
    Status::from_result(&r)
}

fn sb01dd_fortran(p: &mut Problem) -> Status {
    let mut indcon = p.ints[0];
    let mut nblk: Vec<i32> = p.ints[2..].to_vec();
    let [a, b, z, wr, wi, y, g] = &mut p.mats[..] else { unreachable!() };
    let (nu, mu) = (a.nrows(), b.ncols());
    let (mut n, mut m) = (dim(nu), dim(mu));
    let mut am = Mat::<f64>::zeros(nu.max(1), nu.max(1));
    am.as_mut().submatrix_mut(0, 0, nu, nu).copy_from(a.as_ref());
    let mut bm = Mat::<f64>::zeros(nu.max(1), mu.max(1));
    bm.as_mut().submatrix_mut(0, 0, nu, mu).copy_from(b.as_ref());
    let mut zm = Mat::<f64>::zeros(nu.max(1), nu.max(1));
    zm.as_mut().submatrix_mut(0, 0, nu, nu).copy_from(z.as_ref());
    let mut gm = Mat::<f64>::zeros(mu.max(1), nu.max(1));
    let (mut lda, mut ldb, mut ldz, mut ldg) = (ld(&am), ld(&bm), ld(&zm), ld(&gm));
    let mut wrv = colv(wr);
    wrv.push(0.0);
    let mut wiv = colv(wi);
    wiv.push(0.0);
    let mut yv = colv(y);
    yv.push(0.0);
    let mut count = 0;
    let mut tol = 0.0;
    let mut iwork = vec![0i32; mu.max(1)];
    let mut ldwork = dim((mu * nu).max(mu * mu + 2 * nu + 4 * mu).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    unsafe {
        ffi::sb01dd_(
            &mut n,
            &mut m,
            &mut indcon,
            am.as_ptr_mut(),
            &mut lda,
            bm.as_ptr_mut(),
            &mut ldb,
            nblk.as_mut_ptr(),
            wrv.as_mut_ptr(),
            wiv.as_mut_ptr(),
            zm.as_ptr_mut(),
            &mut ldz,
            yv.as_mut_ptr(),
            &mut count,
            gm.as_ptr_mut(),
            &mut ldg,
            &mut tol,
            iwork.as_mut_ptr(),
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
        );
    }
    if info == 0 {
        *a = am.submatrix(0, 0, nu, nu).to_owned();
        *b = bm.submatrix(0, 0, nu, mu).to_owned();
        *z = zm.submatrix(0, 0, nu, nu).to_owned();
        *g = gm.submatrix(0, 0, mu, nu).to_owned();
        p.ints[1] = count;
    }
    Status::from_info(info)
}

// ---------------------------------------------------------------- SB01FY
// ints: [discr]; mats: [a, b, f, v]

fn sb01fy_make(_: usize, rng: &mut SmallRng) -> Problem {
    let n = rng.random_range(1..3usize);
    let m = rng.random_range(1..4usize);
    let discr = rng.random_range(0..2);
    // Unstable (or divergent) A, sometimes stable to exercise INFO = 2; for
    // n = 2 complex eigenvalues, sometimes real ones (INFO = 3).
    let bad = rng.random_range(0..6) == 0;
    let re = match (discr == 1, bad) {
        (false, false) => rng.random_range(0.2..2.0),
        (false, true) => rng.random_range(-2.0..-0.2),
        (true, false) => rng.random_range(1.2..2.0) * if rng.random_range(0..2) == 0 { 1.0 } else { -1.0 },
        (true, true) => rng.random_range(-0.5..0.5),
    };
    let a = if n == 1 {
        Mat::from_fn(1, 1, |_, _| re)
    } else {
        let w = rng.random_range(0.3..1.5);
        let real_eigs = rng.random_range(0..6) == 0;
        let (p, q) = if real_eigs { (w, w) } else { (w, -w) };
        let mut a = Mat::from_fn(2, 2, |i, j| if i == j { re } else if i == 0 { p } else { q });
        a[(0, 0)] += rng.random_range(-0.1..0.1);
        a
    };
    let b = random_mat(rng, n, m);
    Problem { mats: vec![a, b, Mat::zeros(m, n), Mat::zeros(m, m)], ints: vec![discr], ..Default::default() }
}

fn sb01fy_rust(p: &mut Problem) -> Status {
    let discr = p.ints[0] == 1;
    let [a, b, f, v] = &mut p.mats[..] else { unreachable!() };
    let r = sb01fy(discr, a.as_ref(), b.as_ref());
    if let Ok(o) = &r {
        *f = o.f.clone();
        *v = o.v.clone();
    }
    Status::from_result(&r)
}

fn sb01fy_fortran(p: &mut Problem) -> Status {
    let mut discr = p.ints[0];
    let [a, b, f, v] = &mut p.mats[..] else { unreachable!() };
    let (nu, mu) = (a.nrows(), b.ncols());
    let (mut n, mut m) = (dim(nu), dim(mu));
    let mut am = a.clone();
    let mut bm = b.clone();
    let mut fm = Mat::<f64>::zeros(mu.max(2), 2);
    let mut vm = Mat::<f64>::zeros(mu, mu);
    let (mut lda, mut ldb, mut ldf, mut ldv) = (ld(&am), ld(&bm), ld(&fm), ld(&vm));
    let mut info = 0;
    unsafe {
        ffi::sb01fy_(
            &mut discr,
            &mut n,
            &mut m,
            am.as_ptr_mut(),
            &mut lda,
            bm.as_ptr_mut(),
            &mut ldb,
            fm.as_ptr_mut(),
            &mut ldf,
            vm.as_ptr_mut(),
            &mut ldv,
            &mut info,
        );
    }
    if info == 0 {
        *f = fm.submatrix(0, 0, mu, nu).to_owned();
        // Only the upper triangle of V is defined.
        let mut vv = vm;
        keep_triangle(&mut vv, true);
        *v = vv;
    }
    Status::from_info(info)
}
