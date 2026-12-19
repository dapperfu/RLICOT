//! Comparison cases for port group p08 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab09::Stdom;
use rlicot::a::ag08::Equil;
use rlicot::t::tb01::{Tb01ldJoba, Tb01pdJob, tb01ld, tb01pd};
use rlicot::t::tb03::tb03ad;
use rlicot::t::tb04::{PolyOrder, tb04ay, tb04bd, tb04cd};
use rlicot::t::tc01::Leri;

/// Purpose: The comparison cases of group p08.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "tb01ld", clean: tb01ld_clean, make: tb01ld_make, rust: tb01ld_rust, fortran: tb01ld_fortran, illegal: &[tb01ld_bad_alpha], tol_k: 200.0, ..Case::DEFAULT },
    Case { name: "tb01pd", make: tb01pd_make, rust: tb01pd_rust, fortran: tb01pd_fortran, clean: tb01pd_clean, illegal: &[tb01pd_bad_c], tol_k: 200.0, ..Case::DEFAULT },
    Case { name: "tb03ad", make: tb03ad_make, rust: tb03ad_rust, fortran: tb03ad_fortran, clean: tb03ad_clean, illegal: &[tb03ad_bad_d], tol_k: 2000.0, ..Case::DEFAULT },
    Case { name: "tb04ay", make: tb04ay_make, rust: tb04ay_rust, fortran: tb04ay_fortran, tol_k: 2000.0, ..Case::DEFAULT },
    Case { name: "tb04bd", make: tb04bd_make, rust: tb04bd_rust, fortran: tb04bd_fortran, illegal: &[tb04bd_bad_md], tol_k: 2000.0, ..Case::DEFAULT },
    Case { name: "tb04cd", make: tb04cd_make, rust: tb04cd_rust, fortran: tb04cd_fortran, illegal: &[tb04cd_bad_b], tol_k: 2000.0, ..Case::DEFAULT },
];

const EQUIL: [(Equil, u8); 2] = [(Equil::NoScale, b'N'), (Equil::Scale, b'S')];

/// Rank tolerance passed to TB01UD/TB01ZD. The default N*EPS bound sits at rounding level, so a
/// structurally zero entry (the generated uncontrollable/unobservable parts) can fall on either
/// side of it in the two implementations; 1e-10 decides those entries the same way.
const TOL: f64 = 1e-10;

fn col(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

/// Zero everything outside the leading `r x c` block.
fn keep_lead(a: &mut Mat<f64>, r: usize, c: usize) {
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if i >= r || j >= c {
                a[(i, j)] = 0.0;
            }
        }
    }
}

/// Random state-space system of order `n` with an uncontrollable trailing
/// part (zero rows of B, block triangular A) on odd seeds and an unobservable
/// leading part (zero columns of C) on some seeds, so the reductions do work.
fn system(rng: &mut SmallRng, n: usize, m: usize, p: usize, bcols: usize, crows: usize) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let mut a = random_mat(rng, n, n);
    let mut b = Mat::zeros(n, bcols);
    let mut c = Mat::zeros(crows, n);
    b.as_mut().submatrix_mut(0, 0, n, m).copy_from(random_mat(rng, n, m));
    c.as_mut().submatrix_mut(0, 0, p, n).copy_from(random_mat(rng, p, n));
    let kind: u32 = rng.random_range(0..3);
    if n >= 3 && kind == 1 {
        let k = n / 3;
        for i in n - k..n {
            for j in 0..n - k {
                a[(i, j)] = 0.0;
            }
            for j in 0..m {
                b[(i, j)] = 0.0;
            }
        }
    } else if n >= 3 && kind == 2 {
        let k = n / 3;
        for j in 0..k {
            for i in k..n {
                a[(i, j)] = 0.0;
            }
            for i in 0..p {
                c[(i, j)] = 0.0;
            }
        }
    }
    (a, b, c)
}

// ---- TB01LD. mats = [A, B, C, U, WR, WI]; scalars = [alpha]; ints = [dico, stdom, joba] + [ndim] ----

const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const STDOM: [(Stdom, u8); 2] = [(Stdom::Stable, b'S'), (Stdom::Unstable, b'U')];
const JOBA: [(Tb01ldJoba, u8); 2] = [(Tb01ldJoba::General, b'G'), (Tb01ldJoba::Schur, b'S')];

fn tb01ld_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (n / 2 + 1, (n + 1) / 2);
    let dico = rng.random_range(0..2);
    let joba = rng.random_range(0..2);
    let mut a = random_mat(rng, n, n);
    if joba == 1 {
        // Real Schur form: triangular with standardized 2x2 blocks [x y; -z x], y z > 0.
        for j in 0..n {
            for i in j + 1..n {
                a[(i, j)] = 0.0;
            }
        }
        let mut j = 0;
        while j + 1 < n {
            if rng.random_range(0..2) == 0 {
                a[(j + 1, j + 1)] = a[(j, j)];
                a[(j, j + 1)] = a[(j, j + 1)].abs() + 0.1;
                a[(j + 1, j)] = -(rng.random_range(0.1..1.0));
                j += 2;
            } else {
                j += 1;
            }
        }
    }
    let alpha = if dico == 1 { rng.random_range(0.0..1.2) } else { rng.random_range(-0.5..0.5) };
    let mats = vec![a, random_mat(rng, n, m), random_mat(rng, p, n), Mat::zeros(n, n), Mat::zeros(n, 1), Mat::zeros(n, 1)];
    Problem { mats, scalars: vec![alpha], ints: vec![dico, rng.random_range(0..2), joba] }
}

fn tb01ld_rust(pr: &mut Problem) -> Status {
    let (dico, stdom, joba) = (pick(&DICO, pr.ints[0]).0, pick(&STDOM, pr.ints[1]).0, pick(&JOBA, pr.ints[2]).0);
    let [a, b, c, u, wr, wi] = &mut pr.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (mut er, mut ei) = (vec![0.0; n], vec![0.0; n]);
    let r = tb01ld(dico, stdom, joba, pr.scalars[0], a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), &mut er, &mut ei);
    *wr = col(&er);
    *wi = col(&ei);
    if let Ok(nd) = r {
        pr.ints.push(nd as i32);
    }
    Status::from_result(&r)
}

fn tb01ld_fortran(pr: &mut Problem) -> Status {
    let (dico, stdom, joba) = (pick(&DICO, pr.ints[0]).1, pick(&STDOM, pr.ints[1]).1, pick(&JOBA, pr.ints[2]).1);
    let mut alpha = pr.scalars[0];
    let [a, b, c, u, wr, wi] = &mut pr.mats[..] else { unreachable!() };
    let (mut n, mut m, mut p) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()));
    let (mut lda, mut ldb, mut ldc, mut ldu) = (ld(a), ld(b), ld(c), ld(u));
    let (mut ndim, mut info) = (0, 0);
    let nn = a.nrows();
    let mut ldwork = dim((3 * nn).max(nn * (b.ncols() + c.nrows())).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tb01ld_(&dico, &stdom, &joba, &mut n, &mut m, &mut p, &mut alpha, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, &mut ndim, u.as_ptr_mut(), &mut ldu, wr.as_ptr_mut(), wi.as_ptr_mut(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info == 0 {
        pr.ints.push(ndim);
    }
    Status::from_info(info)
}

/// Purpose: For orders above 5 keep only basis-independent outputs: NDIM, the eigenvalues
/// (in Schur order), and the Markov parameters C B and C A B of the transformed system.
/// Rationale: From order 17 up the two implementations return different, equally valid
/// orthogonal bases for some 2x2 blocks (rounding-level differences in DGEES/DTREXC swaps
/// decide the DLANV2 rotation), so A, B, C and U differ by an orthogonal similarity there.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn tb01ld_clean(pr: &mut Problem) {
    let n = pr.mats[0].nrows();
    if n <= 5 {
        return;
    }
    let (a, b, c) = (&pr.mats[0], &pr.mats[1], &pr.mats[2]);
    let cb: Mat<f64> = c * b;
    let cab: Mat<f64> = c * a * b;
    let (wr, wi) = (pr.mats[4].clone(), pr.mats[5].clone());
    pr.mats = vec![wr, wi, cb, cab];
}

/// Discrete system with ALPHA < 0: Rust "ALPHA", Fortran INFO = -7.
fn tb01ld_bad_alpha() -> Problem {
    let mats = vec![Mat::identity(3, 3), Mat::zeros(3, 1), Mat::zeros(1, 3), Mat::zeros(3, 3), Mat::zeros(3, 1), Mat::zeros(3, 1)];
    Problem { mats, scalars: vec![-1.0], ints: vec![1, 0, 1] }
}

// ---- TB01PD. mats = [A, B (n x mx), C (mx x n)]; ints = [job, equil, m, p] + [nr, iwork(1..n)] ----

const JOB: [(Tb01pdJob, u8); 3] = [(Tb01pdJob::Minimal, b'M'), (Tb01pdJob::Controllable, b'C'), (Tb01pdJob::Observable, b'O')];

fn tb01pd_make(n: usize, rng: &mut SmallRng) -> Problem {
    // Orders above 12 give rank decisions within rounding of TOL in random staircase forms.
    let n = n.min(12);
    let (m, p) = (rng.random_range(1..=3usize), rng.random_range(1..=3usize));
    let mx = m.max(p);
    let (a, b, c) = system(rng, n, m, p, mx, mx);
    Problem { mats: vec![a, b, c], ints: vec![rng.random_range(0..3), rng.random_range(0..2), m as i32, p as i32], ..Default::default() }
}

fn tb01pd_rust(pr: &mut Problem) -> Status {
    let (job, equil) = (pick(&JOB, pr.ints[0]).0, pick(&EQUIL, pr.ints[1]).0);
    let (m, p) = (pr.ints[2] as usize, pr.ints[3] as usize);
    let [a, b, c] = &mut pr.mats[..] else { unreachable!() };
    let r = tb01pd(job, equil, m, p, a.as_mut(), b.as_mut(), c.as_mut(), TOL);
    if let Ok(r) = &r {
        pr.ints.push(r.nr as i32);
        pr.ints.extend(r.blocks.iter().map(|&x| x as i32));
    }
    Status::from_result(&r)
}

fn tb01pd_fortran(pr: &mut Problem) -> Status {
    let (job, equil) = (pick(&JOB, pr.ints[0]).1, pick(&EQUIL, pr.ints[1]).1);
    let (mut m, mut p) = (pr.ints[2], pr.ints[3]);
    let [a, b, c] = &mut pr.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let mx = m.max(p) as usize;
    let mut n = dim(nn);
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(b), ld(c));
    let (mut nr, mut tol, mut info) = (0, TOL, 0);
    let mut iwork = vec![0i32; nn + mx];
    let mut ldwork = dim(1 + nn + nn.max(3 * mx));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tb01pd_(&job, &equil, &mut n, &mut m, &mut p, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, &mut nr, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    if info == 0 {
        pr.ints.push(nr);
        pr.ints.extend_from_slice(&iwork[..nn]);
    }
    Status::from_info(info)
}

/// Only the leading NR parts of A, B, C are specified on exit.
fn tb01pd_clean(pr: &mut Problem) {
    if pr.ints.len() < 5 {
        return;
    }
    let (m, p, nr) = (pr.ints[2] as usize, pr.ints[3] as usize, pr.ints[4] as usize);
    keep_lead(&mut pr.mats[0], nr, nr);
    keep_lead(&mut pr.mats[1], nr, m);
    keep_lead(&mut pr.mats[2], p, nr);
    fix_state_signs(pr, nr);
}

/// Purpose: Make each state's sign canonical: the first entry above 1e-6 in magnitude of
/// column k of C, else row k of B, else row k of A, is made positive.
/// Rationale: Ties in the column pivoting of TB01UD's rank-revealing QR flip the sign of
/// single states between the two implementations; that similarity by diag(+-1) is an equally
/// valid staircase form.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn fix_state_signs(pr: &mut Problem, nr: usize) {
    for k in 0..nr {
        let first = {
            let (a, b, c) = (&pr.mats[0], &pr.mats[1], &pr.mats[2]);
            (0..c.nrows()).map(|i| c[(i, k)]).chain((0..b.ncols()).map(|j| b[(k, j)])).chain((0..nr).map(|j| a[(k, j)])).find(|x| x.abs() > 1e-6)
        };
        if first.is_some_and(|x| x < 0.0) {
            let [a, b, c, ..] = &mut pr.mats[..] else { unreachable!() };
            for j in 0..a.ncols() {
                a[(k, j)] = -a[(k, j)];
            }
            for i in 0..a.nrows() {
                a[(i, k)] = -a[(i, k)];
            }
            for j in 0..b.ncols() {
                b[(k, j)] = -b[(k, j)];
            }
            for i in 0..c.nrows() {
                c[(i, k)] = -c[(i, k)];
            }
        }
    }
}

/// M = 9 with B and C too small: Rust "B", Fortran LDC < MAX(M,P) (INFO = -11; faer pads
/// the column stride of the 1-row C to at most 8).
fn tb01pd_bad_c() -> Problem {
    Problem { mats: vec![Mat::identity(3, 3), Mat::zeros(3, 2), Mat::zeros(1, 3)], ints: vec![0, 0, 9, 1], ..Default::default() }
}

// ---- TB03AD. mats = [A, B, C, D] + [P, Q, V stacked by coefficient]; ints = [leri, equil, m, p] + [nr, indblk, nblk.., index..] ----

const LERI: [(Leri, u8); 2] = [(Leri::Left, b'L'), (Leri::Right, b'R')];

fn tb03ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = if n == 0 { (0, 0) } else { (rng.random_range(1..=2usize), rng.random_range(1..=2usize)) };
    let mx = m.max(p);
    // More states than max(m,p) so the staircase has at least two blocks: with one block
    // the Fortran reads its uninitialized NREFLC/NCOL (see tb03ad's Constraints).
    let ns = if n == 0 { 0 } else { n.max(mx + 1).min(10) };
    let a = random_mat(rng, ns, ns);
    let mut b = Mat::zeros(ns, mx);
    b.as_mut().submatrix_mut(0, 0, ns, m).copy_from(random_mat(rng, ns, m));
    let mut c = Mat::zeros(mx, ns);
    c.as_mut().submatrix_mut(0, 0, p, ns).copy_from(random_mat(rng, p, ns));
    let mut d = Mat::zeros(mx, mx);
    d.as_mut().submatrix_mut(0, 0, p, m).copy_from(random_mat(rng, p, m));
    Problem { mats: vec![a, b, c, d], ints: vec![rng.random_range(0..2), rng.random_range(0..2), m as i32, p as i32], ..Default::default() }
}

fn hstack(ms: &[Mat<f64>], r: usize, c: usize) -> Mat<f64> {
    Mat::from_fn(r, c * ms.len(), |i, j| ms[j / c][(i, j % c)])
}

fn tb03ad_rust(pr: &mut Problem) -> Status {
    let (leri, equil) = (pick(&LERI, pr.ints[0]).0, pick(&EQUIL, pr.ints[1]).0);
    let (m, p) = (pr.ints[2] as usize, pr.ints[3] as usize);
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let r = tb03ad(leri, equil, m, p, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), TOL);
    if let Ok(r) = &r {
        let porm = if leri == Leri::Left { p } else { m };
        let kp = r.index.iter().copied().max().unwrap_or(0) + 1;
        pr.ints.extend([r.nr as i32, r.nblk.len() as i32]);
        pr.ints.extend(r.nblk.iter().map(|&x| x as i32));
        pr.ints.extend(r.index.iter().map(|&x| x as i32));
        pr.mats.push(hstack(&r.pcoeff[..kp], porm, porm));
        pr.mats.push(hstack(&r.qcoeff[..kp], p, m));
        pr.mats.push(hstack(&r.vcoeff[..kp], porm, r.nr));
    }
    Status::from_result(&r)
}

fn tb03ad_fortran(pr: &mut Problem) -> Status {
    let (leri, equil) = (pick(&LERI, pr.ints[0]).1, pick(&EQUIL, pr.ints[1]).1);
    let (mut m, mut p) = (pr.ints[2], pr.ints[3]);
    let right = leri == b'R';
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let (mu, pu) = (m as usize, p as usize);
    let mx = mu.max(pu).max(1);
    let mut n = dim(nn);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let (mut nr, mut tol, mut info) = (0, TOL, 0);
    let mut index = vec![0i32; mx];
    let depth = nn + 1;
    let (mut l1, mut l2, mut lv2) = (dim(mx), dim(mx), dim(nn.max(1)));
    let (mut q1, mut q2, mut v1) = (l1, l2, l1);
    let mut pc = vec![0.0; mx * mx * depth];
    let mut qc = vec![0.0; mx * mx * depth];
    let mut vc = vec![0.0; mx * nn.max(1) * depth];
    let mut iwork = vec![0i32; nn + mx];
    let mut ldwork = dim(1 + nn + nn.max(3 * mx) + mx * (mx + 2) + 64 * (nn + mx));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tb03ad_(&leri, &equil, &mut n, &mut m, &mut p, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut nr, index.as_mut_ptr(), pc.as_mut_ptr(), &mut l1, &mut l2, qc.as_mut_ptr(), &mut q1, &mut q2, vc.as_mut_ptr(), &mut v1, &mut lv2, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    if info != 0 {
        return Status::from_info(info);
    }
    let porm = if right { mu } else { pu };
    let nru = nr as usize;
    let indblk = iwork[..nn].iter().take_while(|&&x| x != 0).count();
    let kp = index[..porm].iter().copied().max().unwrap_or(0) as usize + 1;
    pr.ints.extend([nr, indblk as i32]);
    pr.ints.extend_from_slice(&iwork[..indblk]);
    pr.ints.extend_from_slice(&index[..porm]);
    let at = |v: &[f64], d1: usize, d2: usize, i: usize, j: usize, k: usize| v[i + j * d1 + k * d1 * d2];
    let pm: Vec<Mat<f64>> = (0..kp).map(|k| Mat::from_fn(porm, porm, |i, j| at(&pc, mx, mx, i, j, k))).collect();
    let qm: Vec<Mat<f64>> = (0..kp).map(|k| Mat::from_fn(pu, mu, |i, j| at(&qc, mx, mx, i, j, k))).collect();
    let vm: Vec<Mat<f64>> = (0..kp).map(|k| Mat::from_fn(porm, nru, |i, j| at(&vc, mx, nn.max(1), i, j, k))).collect();
    pr.mats.push(hstack(&pm, porm, porm));
    pr.mats.push(hstack(&qm, pu, mu));
    pr.mats.push(hstack(&vm, porm, nru));
    Status::Ok
}

/// Only the leading NR parts of A, B, C and the D' (or D) block are specified on exit.
fn tb03ad_clean(pr: &mut Problem) {
    if pr.ints.len() < 5 {
        return;
    }
    let (right, m, p, nr) = (pr.ints[0] == 1, pr.ints[2] as usize, pr.ints[3] as usize, pr.ints[4] as usize);
    keep_lead(&mut pr.mats[0], nr, nr);
    keep_lead(&mut pr.mats[1], nr, m);
    keep_lead(&mut pr.mats[2], p, nr);
    if right { keep_lead(&mut pr.mats[3], m, p) } else { keep_lead(&mut pr.mats[3], p, m) }
}

/// M = 9 with B, C, D too small: Rust "B", Fortran LDC < MAX(M,P) (INFO = -11).
fn tb03ad_bad_d() -> Problem {
    Problem { mats: vec![Mat::identity(3, 3), Mat::zeros(3, 2), Mat::zeros(2, 3), Mat::zeros(1, 2)], ints: vec![0, 0, 9, 1], ..Default::default() }
}

// ---- TB04AY. mats = [A, B, C, D] + [DCOEFF, UCOEFF stacked]; ints = [ncont, indexd..] ----

fn tb04ay_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ns = n.min(10);
    let (m, p) = (rng.random_range(1..=3usize), rng.random_range(1..=3usize));
    let (a, b, c) = system(rng, ns, m, p, m, p);
    Problem { mats: vec![a, b, c, random_mat(rng, p, m)], ..Default::default() }
}

fn tb04ay_rust(pr: &mut Problem) -> Status {
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let (n, m, p) = (a.nrows(), b.ncols(), c.nrows());
    let r = tb04ay(a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), TOL, TOL);
    if let Ok(r) = &r {
        pr.ints.push(r.ncont as i32);
        pr.ints.extend(r.indexd.iter().map(|&x| x as i32));
        pr.mats.push(r.dcoeff.clone());
        pr.mats.push(hstack(&r.ucoeff, p, m));
        let _ = n;
    }
    Status::from_result(&r)
}

fn tb04ay_fortran(pr: &mut Problem) -> Status {
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let (nn, mu, pu) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut mw, mut pw) = (dim(nn), dim(mu), dim(pu));
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let (mut ncont, mut info) = (0, 0);
    let mut indexd = vec![0i32; pu];
    let mut dco = Mat::<f64>::zeros(pu, nn + 1);
    let mut lddcoe = ld(&dco);
    let (mut u1, mut u2) = (dim(pu), dim(mu));
    let mut uco = vec![0.0; pu * mu * (nn + 1)];
    let mut n1 = dim(nn.max(1));
    let mut at = vec![0.0; nn.max(1) * nn.max(1)];
    let mut tau = vec![0.0; nn.max(1)];
    let (mut tol1, mut tol2) = (TOL, TOL);
    let mut iwork = vec![0i32; nn + mu];
    let mut ldwork = dim(1 + nn * (nn + 1) + nn * mu + 2 * nn + nn.max(mu) + 3 * mu + pu + 64 * (nn + mu + pu));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tb04ay_(&mut n, &mut mw, &mut pw, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut ncont, indexd.as_mut_ptr(), dco.as_ptr_mut(), &mut lddcoe, uco.as_mut_ptr(), &mut u1, &mut u2, at.as_mut_ptr(), &mut n1, tau.as_mut_ptr(), &mut tol1, &mut tol2, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    if info == 0 {
        pr.ints.push(ncont);
        pr.ints.extend_from_slice(&indexd);
        pr.mats.push(dco);
        let um: Vec<Mat<f64>> = (0..=nn).map(|k| Mat::from_fn(pu, mu, |i, j| uco[i + j * pu + k * pu * mu])).collect();
        pr.mats.push(hstack(&um, pu, mu));
    }
    Status::from_info(info)
}

// ---- TB04BD. mats = [A, B, C, D] + [GN, GD]; ints = [withd, order, equil, md] + [ign.., igd..] ----

const ORDER: [(PolyOrder, u8); 2] = [(PolyOrder::Increasing, b'I'), (PolyOrder::Decreasing, b'D')];

fn tb04_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ns = n.min(10);
    let (m, p) = (rng.random_range(1..=3usize), rng.random_range(1..=3usize));
    let (a, b, c) = system(rng, ns, m, p, m, p);
    let mut d = random_mat(rng, p, m);
    if rng.random_range(0..2) == 0 {
        d[(0, 0)] = 0.0;
    }
    Problem { mats: vec![a, b, c, d], ints: vec![rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2), ns as i32 + 1], ..Default::default() }
}

fn tb04bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    tb04_make(n, rng)
}

fn tb04bd_rust(pr: &mut Problem) -> Status {
    let (withd, order, equil, md) = (pr.ints[0] == 1, pick(&ORDER, pr.ints[1]).0, pick(&EQUIL, pr.ints[2]).0, pr.ints[3].max(0) as usize);
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let r = tb04bd(order, equil, md, a.as_mut(), b.as_mut(), c.as_mut(), withd.then(|| d.as_ref()), TOL);
    if let Ok(r) = &r {
        pr.ints.extend(r.ign.iter().chain(&r.igd).map(|&x| x as i32));
        pr.mats.push(col(&r.gn));
        pr.mats.push(col(&r.gd));
    }
    Status::from_result(&r)
}

fn tb04bd_fortran(pr: &mut Problem) -> Status {
    let (jobd, order, equil, mut md) = (if pr.ints[0] == 1 { b'D' } else { b'Z' }, pick(&ORDER, pr.ints[1]).1, pick(&EQUIL, pr.ints[2]).1, pr.ints[3]);
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let (nn, mu, pu) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut p) = (dim(nn), dim(mu), dim(pu));
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let (mut ldign, mut ldigd) = (dim(pu.max(1)), dim(pu.max(1)));
    let mut ign = vec![0i32; pu.max(1) * mu.max(1)];
    let mut igd = ign.clone();
    let len = pu * mu * md.max(0) as usize;
    let (mut gn, mut gd) = (vec![0.0; len.max(1)], vec![0.0; len.max(1)]);
    let (mut tol, mut info) = (TOL, 0);
    let mut iwork = vec![0i32; nn.max(1)];
    let mut ldwork = dim(1 + nn * (nn + pu) + (nn + nn.max(pu)).max(nn * (2 * nn + 5)) + 64 * nn);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tb04bd_(&jobd, &order, &equil, &mut n, &mut m, &mut p, &mut md, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, ign.as_mut_ptr(), &mut ldign, igd.as_mut_ptr(), &mut ldigd, gn.as_mut_ptr(), gd.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info == 0 {
        let lp = pu.max(1);
        let deg = |v: &[i32]| (0..mu).flat_map(|j| (0..pu).map(move |i| (i, j))).map(|(i, j)| v[i + j * lp]).collect::<Vec<_>>();
        pr.ints.extend(deg(&ign));
        pr.ints.extend(deg(&igd));
        pr.mats.push(col(&gn[..len]));
        pr.mats.push(col(&gd[..len]));
    }
    Status::from_info(info)
}

/// MD = 0: Rust "MD", Fortran INFO = -7.
fn tb04bd_bad_md() -> Problem {
    Problem { mats: vec![Mat::identity(3, 3), Mat::zeros(3, 1), Mat::zeros(1, 3), Mat::zeros(1, 1)], ints: vec![0, 0, 0, 0], ..Default::default() }
}

// ---- TB04CD. mats = [A, B, C, D] + [ZR, ZI, PR, PI, GAINS]; ints = [withd, -, equil, npz] + [nz.., np..] ----

fn tb04cd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut pr = tb04_make(n, rng);
    pr.ints[3] = (pr.mats[0].nrows() as i32).max(1);
    pr
}

fn tb04cd_rust(pr: &mut Problem) -> Status {
    let (withd, equil, npz) = (pr.ints[0] == 1, pick(&EQUIL, pr.ints[2]).0, pr.ints[3].max(0) as usize);
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let r = tb04cd(equil, npz, a.as_mut(), b.as_mut(), c.as_mut(), withd.then(|| d.as_ref()), TOL);
    if let Ok(r) = &r {
        pr.ints.extend(r.nz.iter().chain(&r.np).map(|&x| x as i32));
        pr.mats.extend([col(&r.zerosr), col(&r.zerosi), col(&r.polesr), col(&r.polesi), r.gains.clone()]);
    }
    Status::from_result(&r)
}

fn tb04cd_fortran(pr: &mut Problem) -> Status {
    let (jobd, equil, mut npz) = (if pr.ints[0] == 1 { b'D' } else { b'Z' }, pick(&EQUIL, pr.ints[2]).1, pr.ints[3]);
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let (nn, mu, pu) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut p) = (dim(nn), dim(mu), dim(pu));
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let lp = pu.max(1);
    let (mut ldnz, mut ldnp) = (dim(lp), dim(lp));
    let mut nz = vec![0i32; lp * mu.max(1)];
    let mut np = nz.clone();
    let len = pu * mu * npz.max(0) as usize;
    let mut v = vec![vec![0.0; len.max(1)]; 4];
    let mut gains = Mat::<f64>::zeros(pu, mu);
    let mut ldgain = ld(&gains);
    let (mut tol, mut info) = (TOL, 0);
    let mut iwork = vec![0i32; nn.max(1)];
    let mut ldwork = dim(1 + nn * (nn + pu) + (nn + nn.max(pu)).max(nn * (2 * nn + 3)) + 64 * nn);
    let mut dwork = vec![0.0; ldwork as usize];
    let [zr, zi, pr_, pi] = &mut v[..] else { unreachable!() };
    unsafe {
        ffi::tb04cd_(&jobd, &equil, &mut n, &mut m, &mut p, &mut npz, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, nz.as_mut_ptr(), &mut ldnz, np.as_mut_ptr(), &mut ldnp, zr.as_mut_ptr(), zi.as_mut_ptr(), pr_.as_mut_ptr(), pi.as_mut_ptr(), gains.as_ptr_mut(), &mut ldgain, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    if info == 0 {
        let cnt = |w: &[i32]| (0..mu).flat_map(|j| (0..pu).map(move |i| (i, j))).map(|(i, j)| w[i + j * lp]).collect::<Vec<_>>();
        pr.ints.extend(cnt(&nz));
        pr.ints.extend(cnt(&np));
        let vs: Vec<Mat<f64>> = v.iter().map(|x| col(&x[..len])).collect();
        pr.mats.extend(vs);
        pr.mats.push(gains);
    }
    Status::from_info(info)
}

/// B with 1 row for n = 9: Rust "B", Fortran LDB < N (INFO = -10).
fn tb04cd_bad_b() -> Problem {
    Problem { mats: vec![Mat::identity(9, 9), Mat::zeros(1, 1), Mat::zeros(1, 9), Mat::zeros(1, 1)], ints: vec![0, 0, 0, 9], ..Default::default() }
}
