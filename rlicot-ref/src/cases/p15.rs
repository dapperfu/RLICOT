//! Comparison cases for port group p15 (routines ported in the 112-routine follow-up):
//! SG03BD, TB01KD, TB04AD.
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab09::Stdom;
use rlicot::s::sg03::sg03bd;
use rlicot::t::tb01::{tb01kd, Tb01ldJoba};
use rlicot::t::tb04::{tb04ad, Tb04adRowcol};

/// Purpose: The comparison cases of group p15.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "sg03bd", make: sg03bd_make, rust: sg03bd_rust, fortran: sg03bd_fortran, clean: sg03bd_clean, illegal: &[sg03bd_bad_e], tol_k: 2000.0, ..Case::DEFAULT },
    Case { name: "tb01kd", make: tb01kd_make, rust: tb01kd_rust, fortran: tb01kd_fortran, clean: tb01kd_clean, illegal: &[tb01kd_bad_alpha], tol_k: 2000.0, ..Case::DEFAULT },
    Case { name: "tb04ad", make: tb04ad_make, rust: tb04ad_rust, fortran: tb04ad_fortran, illegal: &[tb04ad_bad_d], tol_k: 2000.0, ..Case::DEFAULT },
];

const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const TRANS2: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];

fn orthogonal(n: usize, rng: &mut SmallRng) -> Mat<f64> {
    if n == 0 {
        return Mat::zeros(0, 0);
    }
    random_mat(rng, n, n).qr().compute_Q()
}

/// Upper quasitriangular A and upper triangular E whose pencil is c-stable
/// (or d-stable), with standardized 2x2 blocks having complex eigenvalues.
fn stable_schur(n: usize, rng: &mut SmallRng, discrete: bool) -> (Mat<f64>, Mat<f64>) {
    let mut a = Mat::<f64>::zeros(n, n);
    let mut e = Mat::<f64>::zeros(n, n);
    let mut i = 0;
    while i < n {
        let ee: f64 = rng.random_range(0.5..1.5);
        if i + 1 < n && rng.random_bool(0.4) {
            e[(i, i)] = ee;
            e[(i + 1, i + 1)] = ee;
            let blk = if discrete {
                let (r, t): (f64, f64) = (rng.random_range(0.1..0.9), rng.random_range(0.3..2.5));
                [[r * t.cos(), r * t.sin()], [-r * t.sin(), r * t.cos()]]
            } else {
                let (al, be, ga): (f64, f64, f64) =
                    (rng.random_range(0.2..1.2), rng.random_range(0.5..1.5), rng.random_range(0.5..1.5));
                [[-al, be], [-ga, -al]]
            };
            for p in 0..2 {
                for q in 0..2 {
                    a[(i + p, i + q)] = ee * blk[p][q];
                }
            }
            i += 2;
        } else {
            e[(i, i)] = ee;
            a[(i, i)] = ee * if discrete { rng.random_range(-0.9..0.9) } else { -rng.random_range(0.1..1.1) };
            i += 1;
        }
    }
    for j in 0..n {
        for i in 0..j {
            if a[(i, j)] == 0.0 || i + 1 < j || (i + 1 == j && a[(j, i)] == 0.0) {
                a[(i, j)] += 0.3 * rng.random_range(-1.0..1.0);
            }
            e[(i, j)] = 0.3 * rng.random_range(-1.0..1.0);
        }
    }
    (a, e)
}

// ---- SG03BD. mats = [A, E, Q, Z, B (storage), U]; scalars = [scale];
//      ints = [dico, fact, trans, m] + [perturbed] ----

fn sg03bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.min(12);
    let (dico, fact, trans) = (rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2));
    let m = rng.random_range(0..=n + 2);
    let (s, t) = stable_schur(n, rng, dico == 1);
    let (q, z) = (orthogonal(n, rng), orthogonal(n, rng));
    let (a, e) = if fact == 1 { (s, t) } else { (&q * &s * z.transpose(), &q * &t * z.transpose()) };
    let mx = m.max(n);
    // Fortran storage: LDB >= max(m,n) rows and n columns (TRANS = 'N'), or n rows and max(m,n) columns ('T').
    let mut b = if trans == 0 { Mat::zeros(mx, n) } else { Mat::zeros(n, mx) };
    let r = if trans == 0 { random_mat(rng, m, n) } else { random_mat(rng, n, m) };
    b.as_mut().submatrix_mut(0, 0, r.nrows(), r.ncols()).copy_from(&r);
    let (q, z) = if fact == 1 { (q, z) } else { (Mat::zeros(n, n), Mat::zeros(n, n)) };
    Problem { mats: vec![a, e, q, z, b, Mat::zeros(n, n)], scalars: vec![1.0], ints: vec![dico, fact, trans, m as i32] }
}

fn sg03bd_rust(pr: &mut Problem) -> Status {
    let (dico, trans) = (pick(&DICO, pr.ints[0]).0, pick(&TRANS2, pr.ints[2]).0);
    let (fact, m) = (pr.ints[1] == 1, pr.ints[3] as usize);
    let [a, e, q, z, b, u] = &mut pr.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (br, bc) = if trans == Trans::No { (m, n) } else { (n, m) };
    // A too small B (illegal-argument case) is passed whole for the Rust shape check.
    let bin = if b.nrows() >= br && b.ncols() >= bc { b.as_ref().submatrix(0, 0, br, bc) } else { b.as_ref() };
    let qz = if fact { Some((q.as_ref(), z.as_ref())) } else { None };
    let r = sg03bd(dico, trans, a.as_mut(), e.as_mut(), qz, bin);
    let mut perturbed = 0;
    if let Ok(o) = &r {
        if !fact {
            q.copy_from(&o.q);
            z.copy_from(&o.z);
        }
        u.copy_from(&o.u);
        pr.scalars[0] = o.scale;
        perturbed = o.perturbed as i32;
    }
    pr.ints.push(perturbed);
    Status::from_result(&r)
}

fn sg03bd_fortran(pr: &mut Problem) -> Status {
    let (dico, trans) = (pick(&DICO, pr.ints[0]).1, pick(&TRANS2, pr.ints[2]).1);
    let fact = if pr.ints[1] == 1 { b'F' } else { b'N' };
    let mut m = pr.ints[3];
    let [a, e, q, z, b, u] = &mut pr.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let mut n = dim(nn);
    let (mut lda, mut ldq, mut ldz, mut ldb, mut info) = (ld(a), ld(q), ld(z), ld(b), 0);
    // A too small E (illegal-argument case) is passed with LDE = its row count.
    let mut lde = if e.nrows() < nn { dim(e.nrows().max(1)) } else { ld(e) };
    let mut scale = 1.0;
    let (mut ar, mut ai, mut be) = (vec![0.0; nn + 1], vec![0.0; nn + 1], vec![0.0; nn + 1]);
    let mx = (m as usize).max(nn);
    let mut ldwork = dim((6 * nn).max(nn * mx).max(nn * nn) + 64 * (nn + 1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::sg03bd_(&dico, &fact, &trans, &mut n, &mut m, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde, q.as_ptr_mut(), &mut ldq,
            z.as_ptr_mut(), &mut ldz, b.as_ptr_mut(), &mut ldb, &mut scale, ar.as_mut_ptr(), ai.as_mut_ptr(), be.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    // INFO = 1 is a warning (perturbed reduced equation); U is still returned.
    let mut perturbed = 0;
    if info == 1 {
        perturbed = 1;
        info = 0;
    }
    if info == 0 {
        u.copy_from(b.as_ref().submatrix(0, 0, nn, nn));
        pr.scalars[0] = scale;
    }
    pr.ints.push(perturbed);
    Status::from_info(info)
}

/// Purpose: Compare only U and SCALE (and the given A, E, Q, Z for FACT = 'F').
/// Rationale: B is workspace in both; for FACT = 'N' the generalized Schur form is not unique
/// (faer's QZ versus DGEGS), but the Cholesky factor with non-negative diagonal is.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn sg03bd_clean(pr: &mut Problem) {
    pr.mats[4].fill(0.0);
    if pr.ints[1] == 0 {
        for k in 0..4 {
            pr.mats[k].fill(0.0);
        }
    }
}

/// E is 2 x 2 with N = 3: Rust "E", Fortran LDE = 2 < N (INFO = -9).
fn sg03bd_bad_e() -> Problem {
    let mats = vec![Mat::<f64>::identity(3, 3) * -1.0, Mat::identity(2, 2), Mat::identity(3, 3), Mat::identity(3, 3), Mat::zeros(3, 3), Mat::zeros(3, 3)];
    Problem { mats, scalars: vec![1.0], ints: vec![0, 1, 0, 3] }
}

// ---- TB01KD. mats = [A, B, C, U, WR, WI]; scalars = [alpha]; ints = [dico, stdom, joba] + [ndim] ----

const STDOM: [(Stdom, u8); 2] = [(Stdom::Stable, b'S'), (Stdom::Unstable, b'U')];
const JOBA: [(Tb01ldJoba, u8); 2] = [(Tb01ldJoba::General, b'G'), (Tb01ldJoba::Schur, b'S')];

fn col(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

fn tb01kd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.min(17);
    let (m, p) = (n / 2 + 1, (n + 1) / 2);
    let dico = rng.random_range(0..2);
    let joba = rng.random_range(0..2);
    let mut a = random_mat(rng, n, n);
    if joba == 1 {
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

fn tb01kd_rust(pr: &mut Problem) -> Status {
    let (dico, stdom, joba) = (pick(&DICO, pr.ints[0]).0, pick(&STDOM, pr.ints[1]).0, pick(&JOBA, pr.ints[2]).0);
    let [a, b, c, u, wr, wi] = &mut pr.mats[..] else { unreachable!() };
    let n = a.nrows();
    let (mut er, mut ei) = (vec![0.0; n], vec![0.0; n]);
    let r = tb01kd(dico, stdom, joba, pr.scalars[0], a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), &mut er, &mut ei);
    *wr = col(&er);
    *wi = col(&ei);
    if let Ok(nd) = r {
        pr.ints.push(nd as i32);
    }
    Status::from_result(&r)
}

fn tb01kd_fortran(pr: &mut Problem) -> Status {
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
        ffi::tb01kd_(&dico, &stdom, &joba, &mut n, &mut m, &mut p, &mut alpha, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, &mut ndim, u.as_ptr_mut(), &mut ldu, wr.as_ptr_mut(), wi.as_ptr_mut(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info == 0 {
        pr.ints.push(ndim);
    }
    Status::from_info(info)
}

/// Purpose: For orders above 5 keep only basis-independent outputs: NDIM, the eigenvalues
/// and the Markov parameters C B and C A B of the transformed system.
/// Rationale: As for TB01LD, the two implementations can return different, equally valid
/// bases for some 2x2 Schur blocks at larger orders; similarity invariants agree.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn tb01kd_clean(pr: &mut Problem) {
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
fn tb01kd_bad_alpha() -> Problem {
    let mats = vec![Mat::identity(3, 3), Mat::zeros(3, 1), Mat::zeros(1, 3), Mat::zeros(3, 3), Mat::zeros(3, 1), Mat::zeros(3, 1)];
    Problem { mats, scalars: vec![-1.0], ints: vec![1, 0, 1] }
}

// ---- TB04AD. mats = [A, B, C, D] + [DCOEFF, UCOEFF stacked]; ints = [rowcol] + [nr, index.., nblk..] ----

/// Rank tolerance for TB01UD/TB01ZD (see the TB04AY case in p08: the default sits at rounding level).
const TOL: f64 = 1e-10;

fn hstack(ms: &[Mat<f64>], r: usize, c: usize) -> Mat<f64> {
    Mat::from_fn(r, c * ms.len(), |i, j| ms[j / c][(i, j % c)])
}

fn tb04ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.min(10);
    let (m, p) = (rng.random_range(1..=3usize), rng.random_range(1..=3usize));
    let mut a = random_mat(rng, n, n);
    let mut b = random_mat(rng, n, m);
    // An uncontrollable trailing part on some seeds.
    if n >= 3 && rng.random_range(0..2) == 1 {
        let k = n / 3;
        for i in n - k..n {
            for j in 0..n - k {
                a[(i, j)] = 0.0;
            }
            for j in 0..m {
                b[(i, j)] = 0.0;
            }
        }
    }
    // ROWCOL = 'C' only for n >= 2 (Fortran-reference quirk): TB04AD passes
    // KL = IWORK(1)+IWORK(2)-1 to TB01XD, and for n <= 1 IWORK(2) is not a block
    // order (unset for n = 0; TB01UD's integer workspace IWORK(N+1) for n = 1),
    // so the Fortran returns INFO = -5 where the Rust uses KL = 0.
    let rowcol = if n < 2 { 0 } else { rng.random_range(0..2) };
    Problem { mats: vec![a, b, random_mat(rng, p, n), random_mat(rng, p, m)], ints: vec![rowcol], ..Default::default() }
}

/// Leading nonzero entries of the block orders (what the SLICOT example prints).
fn nonzero_prefix(v: impl Iterator<Item = i32>) -> Vec<i32> {
    v.take_while(|&x| x != 0).collect()
}

fn tb04ad_rust(pr: &mut Problem) -> Status {
    let rc = if pr.ints[0] == 0 { Tb04adRowcol::Rows } else { Tb04adRowcol::Columns };
    let [a, b, c, d] = &mut pr.mats[..] else { unreachable!() };
    let (m, p) = (b.ncols(), c.nrows());
    let r = tb04ad(rc, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), TOL, TOL);
    if let Ok(r) = &r {
        pr.ints.push(r.nr as i32);
        pr.ints.extend(r.index.iter().map(|&x| x as i32));
        pr.ints.extend(nonzero_prefix(r.nblk.iter().map(|&x| x as i32)));
        pr.mats.push(r.dcoeff.clone());
        pr.mats.push(hstack(&r.ucoeff, p, m));
    }
    Status::from_result(&r)
}

fn tb04ad_fortran(pr: &mut Problem) -> Status {
    let cols = pr.ints[0] == 1;
    let rowcol = if cols { b'C' } else { b'R' };
    let [a0, b0, c0, d0] = &mut pr.mats[..] else { unreachable!() };
    let (nn, mu, pu) = (a0.nrows(), b0.ncols(), c0.nrows());
    let mx = mu.max(pu);
    let porm = if cols { mu } else { pu };
    // Fortran storage: B is N x MAX(M,P), C and D have MAX(M,P) rows (ROWCOL = 'C').
    let mut b = Mat::<f64>::zeros(nn, mx);
    let mut c = Mat::<f64>::zeros(mx, nn);
    let mut d = Mat::<f64>::zeros(mx, mx);
    b.as_mut().subcols_mut(0, mu).copy_from(&*b0);
    c.as_mut().subrows_mut(0, pu).copy_from(&*c0);
    let dok = d0.shape() == (pu, mu);
    if dok {
        d.as_mut().submatrix_mut(0, 0, pu, mu).copy_from(&*d0);
    }
    let a = a0;
    let (mut n, mut m, mut p) = (dim(nn), dim(mu), dim(pu));
    // A wrongly shaped D (illegal-argument case) is passed with its own leading dimension.
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(&b), ld(&c));
    let mut ldd = if dok { ld(&d) } else { dim(d0.nrows().max(1)) };
    let (mut nr, mut info) = (0, 0);
    let mut index = vec![0i32; mx.max(1)];
    let mut dco = Mat::<f64>::zeros(porm.max(1), nn + 1);
    let mut lddcoe = ld(&dco);
    let (mut u1, mut u2) = (dim(mx.max(1)), dim(mx.max(1)));
    let mut uco = vec![0.0; mx.max(1) * mx.max(1) * (nn + 1)];
    let (mut tol1, mut tol2) = (TOL, TOL);
    let mut iwork = vec![0i32; nn + mx];
    let mut ldwork = dim(1 + nn * (nn + 1) + nn * mx + 2 * nn + nn.max(mx) + 3 * mx + mx + 64 * (nn + mx));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tb04ad_(&rowcol, &mut n, &mut m, &mut p, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, &mut nr, index.as_mut_ptr(), dco.as_ptr_mut(), &mut lddcoe, uco.as_mut_ptr(), &mut u1, &mut u2,
            &mut tol1, &mut tol2, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    if info == 0 {
        pr.mats[1].copy_from(b.as_ref().subcols(0, mu));
        pr.mats[2].copy_from(c.as_ref().subrows(0, pu));
        pr.mats[3].copy_from(d.as_ref().submatrix(0, 0, pu, mu));
        pr.ints.push(nr);
        pr.ints.extend_from_slice(&index[..porm]);
        pr.ints.extend(nonzero_prefix(iwork[..nn].iter().copied()));
        pr.mats.push(dco.as_ref().subrows(0, porm).to_owned());
        let k1 = mx.max(1);
        let um: Vec<Mat<f64>> = (0..=nn).map(|k| Mat::from_fn(pu, mu, |i, j| uco[i + j * k1 + k * k1 * k1])).collect();
        pr.mats.push(hstack(&um, pu, mu));
    }
    Status::from_info(info)
}

/// D with the wrong shape: Rust "D", Fortran LDD < MAX(1,P) (INFO = -12) with LDD = 1 and P = 2.
fn tb04ad_bad_d() -> Problem {
    Problem { mats: vec![Mat::identity(2, 2), Mat::zeros(2, 1), Mat::zeros(2, 2), Mat::zeros(1, 1)], ints: vec![0], ..Default::default() }
}
