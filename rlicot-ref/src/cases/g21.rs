//! Comparison cases for group g21: sb08gd sb08hd sb08md sb08my sb08nd sb08ny sb10jd sb10ld sb10pd sb10rd sb10td sb10ud sb10wd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use faer::MatRef;
use rlicot::s::{sb08, sb10};

/// SVD-based routines: O(n^3) with a large constant.
const SVD_SIZES: &[usize] = &[4, 16, 64, 128];
/// Polynomial routines: the degree is capped at POLY_MAX, so larger sizes add nothing.
const POLY_SIZES: &[usize] = &[2, 4, 8];
const POLY_MAX: usize = 8;
const SB10_SIZES: &[usize] = &[8, 64, 256];

/// Generous DWORK length for the SB10 routines (all documented minima are below this).
fn big_work(n: usize, m: usize, np: usize) -> usize {
    let s = n + m + np + 8;
    4 * s * s + 64 * s
}

/// Sign of the entry of largest magnitude (1 for an empty or zero vector).
fn dominant_sign(v: impl Iterator<Item = f64>) -> f64 {
    let best = v.fold(0.0f64, |b, x| if x.abs() > b.abs() { x } else { b });
    if best < 0.0 { -1.0 } else { 1.0 }
}

fn gram(x: MatRef<'_, f64>, left: bool) -> Mat<f64> {
    if left { x.transpose() * x } else { x * x.transpose() }
}

// ---- SB08GD / SB08HD: G = R^-1 Q (left) and G = Q R^-1 (right).
// mats = [A, B, C, D, BR or CR, DR]; scalars = [rcond]; ints = [warning] ----

fn sb08g_make(n: usize, rng: &mut SmallRng, right: bool) -> Problem {
    let m = rng.random_range(0..=n / 2 + 2);
    let p = rng.random_range(0..=n / 2 + 2);
    // DR is p x p (GD) or m x m (HD); a shifted diagonal keeps it usually well conditioned.
    let k = if right { m } else { p };
    let mut dr = random_mat(rng, k, k);
    if rng.random_range(0..4) != 0 {
        for i in 0..k {
            dr[(i, i)] += k as f64;
        }
    }
    let r = if right { random_mat(rng, m, n) } else { random_mat(rng, n, p) };
    Problem {
        mats: vec![random_mat(rng, n, n), random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m), r, dr],
        scalars: vec![0.0],
        ints: vec![0],
    }
}

fn sb08gd_make(n: usize, rng: &mut SmallRng) -> Problem {
    sb08g_make(n, rng, false)
}

fn sb08hd_make(n: usize, rng: &mut SmallRng) -> Problem {
    sb08g_make(n, rng, true)
}

fn sb08g_rust(p: &mut Problem, right: bool) -> Status {
    let [a, b, c, d, r, dr] = &mut p.mats[..] else { unreachable!() };
    let res = if right {
        sb08::sb08hd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), r.as_ref(), dr.as_mut())
    } else {
        sb08::sb08gd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), r.as_ref(), dr.as_mut())
    };
    if let Ok((rcond, warn)) = res {
        p.scalars[0] = rcond;
        p.ints[0] = warn as i32;
    }
    Status::from_result(&res)
}

type Sb08gFn = unsafe extern "C" fn(
    *mut i32, *mut i32, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32,
    *mut f64, *mut i32, *mut f64, *mut i32, *mut i32, *mut f64, *mut i32,
);

fn sb08g_fortran(p: &mut Problem, f: Sb08gFn) -> Status {
    let [a, b, c, d, r, dr] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut np) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldr, mut lddr) = (ld(a), ld(b), ld(c), ld(d), ld(r), ld(dr));
    let k = dr.nrows();
    let mut iwork = vec![0i32; k.max(1)];
    let mut dwork = vec![0.0; 4 * k.max(1)];
    let mut info = 0;
    unsafe {
        f(
            &mut n, &mut m, &mut np, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, r.as_ptr_mut(), &mut ldr, dr.as_ptr_mut(), &mut lddr, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut info,
        )
    };
    // INFO = 2 is a warning (RCOND <= EPS) with the results computed, as the Rust `warning` flag.
    if info == 0 || info == 2 {
        p.scalars[0] = dwork[0];
        p.ints[0] = (info == 2) as i32;
        return Status::Ok;
    }
    Status::from_info(info)
}

fn sb08gd_rust(p: &mut Problem) -> Status {
    sb08g_rust(p, false)
}

fn sb08hd_rust(p: &mut Problem) -> Status {
    sb08g_rust(p, true)
}

fn sb08gd_fortran(p: &mut Problem) -> Status {
    sb08g_fortran(p, ffi::sb08gd_)
}

fn sb08hd_fortran(p: &mut Problem) -> Status {
    sb08g_fortran(p, ffi::sb08hd_)
}

// ---- SB08MY / SB08NY: B(s) = A(-s)A(s), B(z) = A(1/z)A(z). mats = [A, B]; scalars = [epsb] ----

fn sb08y_make(n: usize, rng: &mut SmallRng) -> Problem {
    let da = n.min(64);
    Problem { mats: vec![random_mat(rng, da + 1, 1), Mat::zeros(da + 1, 1)], scalars: vec![f64::EPSILON], ..Default::default() }
}

fn sb08my_rust(p: &mut Problem) -> Status {
    let (b, epsb) = sb08::sb08my(p.mats[0].col_as_slice(0), p.scalars[0]);
    p.mats[1].col_as_slice_mut(0).copy_from_slice(&b);
    p.scalars[0] = epsb;
    Status::Ok
}

fn sb08ny_rust(p: &mut Problem) -> Status {
    let (b, epsb) = sb08::sb08ny(p.mats[0].col_as_slice(0));
    p.mats[1].col_as_slice_mut(0).copy_from_slice(&b);
    p.scalars[0] = epsb;
    Status::Ok
}

fn sb08y_fortran(p: &mut Problem, f: unsafe extern "C" fn(*mut i32, *mut f64, *mut f64, *mut f64)) -> Status {
    let [a, b] = &mut p.mats[..] else { unreachable!() };
    let mut da = dim(a.nrows()) - 1;
    unsafe { f(&mut da, a.as_ptr_mut(), b.as_ptr_mut(), &mut p.scalars[0]) };
    Status::Ok
}

fn sb08my_fortran(p: &mut Problem) -> Status {
    sb08y_fortran(p, ffi::sb08my_)
}

fn sb08ny_fortran(p: &mut Problem) -> Status {
    sb08y_fortran(p, ffi::sb08ny_)
}

// ---- SB08MD / SB08ND: spectral factorization. mats = [A, E]; scalars = [res]; ints = [acona] ----

const ACONA: [(sb08::Acona, u8); 2] = [(sb08::Acona::A, b'A'), (sb08::Acona::B, b'B')];

/// A random A(s) (ACONA = 'A') or B = A(-s)A(s) / A(1/z)A(z) computed from one (ACONA = 'B').
/// DA >= 1 for SB08MD: with a constant polynomial (DA = 0) the Fortran returns INFO = 4
/// (MU = (A0/|A0|)**(1/0) and the iteration breaks down) while the Rust port special-cases
/// DA1 = 0 and succeeds; that disagreement is reported, not compared here.
fn sb08d_make(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let da = if discrete { n.min(POLY_MAX) } else { n.clamp(1, POLY_MAX) };
    let mut a = random_mat(rng, da + 1, 1);
    // Keep the leading and constant coefficients away from zero.
    a[(0, 0)] = a[(0, 0)].signum() * (0.5 + a[(0, 0)].abs());
    a[(da, 0)] = a[(da, 0)].signum() * (0.5 + a[(da, 0)].abs());
    let acona = rng.random_range(0..2);
    if acona == 1 {
        let b = if discrete { sb08::sb08ny(a.col_as_slice(0)).0 } else { sb08::sb08my(a.col_as_slice(0), f64::EPSILON).0 };
        a.col_as_slice_mut(0).copy_from_slice(&b);
    }
    Problem { mats: vec![a, Mat::zeros(da + 1, 1)], scalars: vec![0.0], ints: vec![acona] }
}

fn sb08md_make(n: usize, rng: &mut SmallRng) -> Problem {
    sb08d_make(n, rng, false)
}

fn sb08nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    sb08d_make(n, rng, true)
}

fn sb08d_rust(p: &mut Problem, discrete: bool) -> Status {
    let acona = pick(&ACONA, p.ints[0]).0;
    let a = p.mats[0].col_as_slice_mut(0);
    let r = if discrete {
        sb08::sb08nd(acona, a).map(|r| (r.e, r.res))
    } else {
        sb08::sb08md(acona, a).map(|r| (r.e, r.res))
    };
    if let Ok((e, res)) = &r {
        p.mats[1].col_as_slice_mut(0).copy_from_slice(e);
        p.scalars[0] = *res;
    }
    Status::from_result(&r)
}

type Sb08dFn = unsafe extern "C" fn(*const u8, *mut i32, *mut f64, *mut f64, *mut f64, *mut f64, *mut i32, *mut i32, usize);

fn sb08d_fortran(p: &mut Problem, f: Sb08dFn) -> Status {
    let acona = pick(&ACONA, p.ints[0]).1;
    let [a, e] = &mut p.mats[..] else { unreachable!() };
    let mut da = dim(a.nrows()) - 1;
    let mut ldwork = 5 * da.max(0) + 5;
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    unsafe { f(&acona, &mut da, a.as_ptr_mut(), &mut p.scalars[0], e.as_ptr_mut(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1) };
    Status::from_info(info)
}

fn sb08md_rust(p: &mut Problem) -> Status {
    sb08d_rust(p, false)
}

fn sb08nd_rust(p: &mut Problem) -> Status {
    sb08d_rust(p, true)
}

fn sb08md_fortran(p: &mut Problem) -> Status {
    sb08d_fortran(p, ffi::sb08md_)
}

fn sb08nd_fortran(p: &mut Problem) -> Status {
    sb08d_fortran(p, ffi::sb08nd_)
}

/// DA = -1: no coefficients.
fn sb08d_bad_da() -> Problem {
    Problem { mats: vec![Mat::zeros(0, 1), Mat::zeros(0, 1)], scalars: vec![0.0], ints: vec![0] }
}

// ---- SB10JD: descriptor to state-space. mats = [A, B, C, D, E]; ints = [nsys] ----

fn sb10jd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = rng.random_range(1..=n / 2 + 2);
    let np = rng.random_range(1..=n / 2 + 2);
    // E of rank r: full rank half the time, else a product of n x r and r x n factors
    // (r = 0 exercises the "E negligible" branch).
    let r = if rng.random_range(0..2) == 0 { n } else { rng.random_range(0..=n) };
    let e = if r == n {
        let mut e = random_mat(rng, n, n);
        for i in 0..n {
            e[(i, i)] += 2.0;
        }
        e
    } else {
        random_mat(rng, n, r) * random_mat(rng, r, n)
    };
    Problem {
        mats: vec![random_mat(rng, n, n), random_mat(rng, n, m), random_mat(rng, np, n), random_mat(rng, np, m), e],
        ints: vec![0],
        ..Default::default()
    }
}

fn sb10jd_rust(p: &mut Problem) -> Status {
    let [a, b, c, d, e] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10jd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), e.as_ref());
    if let Ok(k) = r {
        p.ints[0] = k as i32;
    }
    Status::from_result(&r)
}

fn sb10jd_fortran(p: &mut Problem) -> Status {
    let [a, b, c, d, e] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut np) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut lde) = (ld(a), ld(b), ld(c), ld(d), ld(e));
    let mut ldwork = dim(big_work(a.nrows(), b.ncols(), c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut nsys, mut info) = (0, 0);
    unsafe {
        ffi::sb10jd_(
            &mut n, &mut m, &mut np, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, e.as_ptr_mut(), &mut lde, &mut nsys, dwork.as_mut_ptr(), &mut ldwork, &mut info,
        )
    };
    p.ints[0] = nsys;
    Status::from_info(info)
}

/// Only the leading NSYS part is defined. Ad, Bd, Cd depend on the signs of the singular
/// vectors of E (Ad -> S Ad S, Bd -> S Bd, Cd -> Cd S, S = diag(+-1)); fix S from the
/// dominant entry of each row of Bd (column of Cd when Bd is empty). Dd is invariant.
/// E holds no useful information on exit and is zeroed.
fn sb10jd_clean(p: &mut Problem) {
    let k = p.ints[0] as usize;
    let [a, b, c, _, e] = &mut p.mats[..] else { unreachable!() };
    e.fill(0.0);
    *a = a.as_ref().submatrix(0, 0, k, k).to_owned();
    *b = b.as_ref().subrows(0, k).to_owned();
    *c = c.as_ref().subcols(0, k).to_owned();
    let s: Vec<f64> = (0..k)
        .map(|i| if b.ncols() > 0 { dominant_sign(b.row(i).iter().copied()) } else { dominant_sign(c.col(i).iter().copied()) })
        .collect();
    for j in 0..k {
        for i in 0..k {
            a[(i, j)] *= s[i] * s[j];
        }
        for i in 0..c.nrows() {
            c[(i, j)] *= s[j];
        }
    }
    for i in 0..k {
        for j in 0..b.ncols() {
            b[(i, j)] *= s[i];
        }
    }
}

// ---- SB10 partitions ----

/// (m1, m2, np1, np2) with m2 <= np1 and np2 <= m1, as the SB10 routines require.
fn sb10_parts(rng: &mut SmallRng) -> (usize, usize, usize, usize) {
    let (m2, np2) = (rng.random_range(1..=3), rng.random_range(1..=3));
    let (nd1, nd2) = (rng.random_range(0..=2), rng.random_range(0..=2));
    (np2 + nd2, m2, m2 + nd1, np2)
}

fn parts_of(p: &Problem) -> (usize, usize) {
    (p.ints[0] as usize, p.ints[1] as usize)
}

fn well_cond(rng: &mut SmallRng, k: usize) -> Mat<f64> {
    let mut t = random_mat(rng, k, k);
    for i in 0..k {
        t[(i, i)] += 2.0 + k as f64;
    }
    t
}

fn sym(rng: &mut SmallRng, n: usize, scale: f64) -> Mat<f64> {
    let x = random_mat(rng, n, n);
    Mat::from_fn(n, n, |i, j| scale * (x[(i, j)] + x[(j, i)]))
}

// ---- SB10LD: closed loop. mats = [A, B, C, D, AK, BK, CK, DK, AC, BC, CC, DC]; ints = [ncon, nmeas] ----

fn sb10ld_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m1, m2, np1, np2) = sb10_parts(rng);
    let (m, np) = (m1 + m2, np1 + np2);
    let mut d = random_mat(rng, np, m);
    // Scale D22 so that I - D22*DK is usually invertible.
    for i in np1..np {
        for j in m1..m {
            d[(i, j)] *= 0.3;
        }
    }
    Problem {
        mats: vec![
            random_mat(rng, n, n),
            random_mat(rng, n, m),
            random_mat(rng, np, n),
            d,
            random_mat(rng, n, n),
            random_mat(rng, n, np2),
            random_mat(rng, m2, n),
            random_mat(rng, m2, np2),
            Mat::zeros(2 * n, 2 * n),
            Mat::zeros(2 * n, m1),
            Mat::zeros(np1, 2 * n),
            Mat::zeros(np1, m1),
        ],
        ints: vec![m2 as i32, np2 as i32],
        ..Default::default()
    }
}

fn sb10ld_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas) = parts_of(p);
    let [a, b, c, d, ak, bk, ck, dk, ac, bc, cc, dc] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10ld(ncon, nmeas, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), ak.as_ref(), bk.as_ref(), ck.as_ref(), dk.as_ref());
    if let Ok((x, y, z, w)) = &r {
        ac.copy_from(x);
        bc.copy_from(y);
        cc.copy_from(z);
        dc.copy_from(w);
    }
    Status::from_result(&r)
}

fn sb10ld_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas) = (p.ints[0], p.ints[1]);
    let [a, b, c, d, ak, bk, ck, dk, ac, bc, cc, dc] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut np) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()));
    let mut lds = [&*a, &*b, &*c, &*d, &*ak, &*bk, &*ck, &*dk, &*ac, &*bc, &*cc, &*dc].map(ld);
    let mut iwork = vec![0i32; 2 * (b.ncols() + c.nrows()) + 8];
    let mut ldwork = dim(big_work(a.nrows(), b.ncols(), c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    let [la, lb, lc, ldd, lak, lbk, lck, ldk, lac, lbc, lcc, ldc] = &mut lds;
    unsafe {
        ffi::sb10ld_(
            &mut n, &mut m, &mut np, &mut ncon, &mut nmeas, a.as_ptr_mut(), la, b.as_ptr_mut(), lb, c.as_ptr_mut(), lc,
            d.as_ptr_mut(), ldd, ak.as_ptr_mut(), lak, bk.as_ptr_mut(), lbk, ck.as_ptr_mut(), lck, dk.as_ptr_mut(), ldk,
            ac.as_ptr_mut(), lac, bc.as_ptr_mut(), lbc, cc.as_ptr_mut(), lcc, dc.as_ptr_mut(), ldc, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut info,
        )
    };
    Status::from_info(info)
}

/// NCON > M.
fn sb10ld_bad_ncon() -> Problem {
    let mut p = sb10ld_make(2, &mut crate::rng(0));
    p.ints[0] = 50;
    p
}

// ---- SB10PD / SB10UD: normalise D12, D21. Outputs depend on SVD signs and null-space bases ----

/// Purpose: Make the SB10PD/SB10UD outputs comparable across SVD implementations.
/// Rationale: TU = V12*inv(S12) and the range columns of Q12 flip sign together (one sign
/// per control), TY = inv(S21)*U21' and the range rows of Q21 likewise (one per measurement);
/// these signs are fixed from the dominant entry of each TU column and TY row and applied to
/// every output they touch. The null-space parts of Q12 and Q21 (C1 rows 0..ND1, B1 columns
/// 0..ND2 and the matching D11 blocks) are fixed only up to an orthogonal rotation, so they
/// are replaced by rotation-invariant Gram matrices (and the Frobenius norm for the doubly
/// rotated D11 block). The D12 and D21 areas hold no useful information and are zeroed.
/// mats = [.., B, C, D, TU, TY] at indices ib..ib+5.
fn sb10_norm_clean(p: &mut Problem, ib: usize, d11: bool, d22: bool) {
    let (m2, np2) = parts_of(p);
    let (m, np) = (p.mats[ib].ncols(), p.mats[ib + 1].nrows());
    let n = p.mats[ib].nrows();
    if n == 0 || m == 0 || np == 0 {
        return;
    }
    let (m1, np1) = (m - m2, np - np2);
    let (nd1, nd2) = (np1 - m2, m1 - np2);
    let [b, c, d, tu, ty] = &mut p.mats[ib..ib + 5] else { unreachable!() };
    for j in 0..m2 {
        let s = dominant_sign(tu.col(j).iter().copied());
        tu.col_mut(j).iter_mut().for_each(|x| *x *= s);
        b.col_mut(m1 + j).iter_mut().for_each(|x| *x *= s);
        c.row_mut(nd1 + j).iter_mut().for_each(|x| *x *= s);
        if d11 {
            (0..m1).for_each(|k| d[(nd1 + j, k)] *= s);
        }
        if d22 {
            (np1..np).for_each(|k| d[(k, m1 + j)] *= s);
        }
    }
    for i in 0..np2 {
        let s = dominant_sign(ty.row(i).iter().copied());
        ty.row_mut(i).iter_mut().for_each(|x| *x *= s);
        c.row_mut(np1 + i).iter_mut().for_each(|x| *x *= s);
        b.col_mut(nd2 + i).iter_mut().for_each(|x| *x *= s);
        if d11 {
            (0..np1).for_each(|k| d[(k, nd2 + i)] *= s);
        }
        if d22 {
            (m1..m).for_each(|k| d[(np1 + i, k)] *= s);
        }
    }
    let mut extra = vec![gram(b.as_ref().subcols(0, nd2), false), gram(c.as_ref().subrows(0, nd1), true)];
    b.as_mut().subcols_mut(0, nd2).fill(0.0);
    c.as_mut().subrows_mut(0, nd1).fill(0.0);
    if d11 {
        extra.push(gram(d.as_ref().submatrix(0, nd2, nd1, np2), true));
        extra.push(gram(d.as_ref().submatrix(nd1, 0, m2, nd2), false));
        let f = d.as_ref().submatrix(0, 0, nd1, nd2).norm_l2();
        extra.push(Mat::from_fn(1, 1, |_, _| f));
        d.as_mut().submatrix_mut(0, 0, nd1, m1).fill(0.0);
        d.as_mut().submatrix_mut(0, 0, np1, nd2).fill(0.0);
    }
    d.as_mut().submatrix_mut(0, m1, np1, m2).fill(0.0);
    d.as_mut().submatrix_mut(np1, 0, np2, m1).fill(0.0);
    p.mats.extend(extra);
}

/// mats = [A, B, C, D, TU, TY]; ints = [ncon, nmeas]; scalars = [rcond1, rcond2]
fn sb10pd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m1, m2, np1, np2) = sb10_parts(rng);
    let (m, np) = (m1 + m2, np1 + np2);
    Problem {
        mats: vec![
            random_mat(rng, n, n),
            random_mat(rng, n, m),
            random_mat(rng, np, n),
            random_mat(rng, np, m),
            Mat::zeros(m2, m2),
            Mat::zeros(np2, np2),
        ],
        ints: vec![m2 as i32, np2 as i32],
        scalars: vec![0.0, 0.0],
    }
}

fn sb10pd_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas) = parts_of(p);
    let [a, b, c, d, tu, ty] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10pd(ncon, nmeas, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0);
    if let Ok(o) = &r {
        tu.copy_from(&o.tu);
        ty.copy_from(&o.ty);
        p.scalars.copy_from_slice(&o.rcond);
    }
    Status::from_result(&r)
}

fn sb10pd_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas) = (p.ints[0], p.ints[1]);
    let [a, b, c, d, tu, ty] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut np) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()));
    let [mut la, mut lb, mut lc, mut ldd, mut ltu, mut lty] = [&*a, &*b, &*c, &*d, &*tu, &*ty].map(ld);
    let mut ldwork = dim(big_work(a.nrows(), b.ncols(), c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut tol, mut info) = (0.0, 0);
    unsafe {
        ffi::sb10pd_(
            &mut n, &mut m, &mut np, &mut ncon, &mut nmeas, a.as_ptr_mut(), &mut la, b.as_ptr_mut(), &mut lb,
            c.as_ptr_mut(), &mut lc, d.as_ptr_mut(), &mut ldd, tu.as_ptr_mut(), &mut ltu, ty.as_ptr_mut(), &mut lty,
            p.scalars.as_mut_ptr(), &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut info,
        )
    };
    Status::from_info(info)
}

fn sb10pd_clean(p: &mut Problem) {
    sb10_norm_clean(p, 1, true, false);
}

/// NCON > M.
fn sb10pd_bad_ncon() -> Problem {
    let mut p = sb10pd_make(2, &mut crate::rng(0));
    p.ints[0] = 50;
    p
}

/// mats = [B, C, D, TU, TY]; ints = [ncon, nmeas]; scalars = [rcond1, rcond2]
fn sb10ud_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut p = sb10pd_make(n, rng);
    p.mats.remove(0);
    p
}

fn sb10ud_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas) = parts_of(p);
    let [b, c, d, tu, ty] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10ud(ncon, nmeas, 0.0, b.as_mut(), c.as_mut(), d.as_mut());
    if let Ok(o) = &r {
        tu.copy_from(&o.tu);
        ty.copy_from(&o.ty);
        p.scalars.copy_from_slice(&o.rcond);
    }
    Status::from_result(&r)
}

fn sb10ud_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas) = (p.ints[0], p.ints[1]);
    let [b, c, d, tu, ty] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut np) = (dim(b.nrows()), dim(b.ncols()), dim(c.nrows()));
    let [mut lb, mut lc, mut ldd, mut ltu, mut lty] = [&*b, &*c, &*d, &*tu, &*ty].map(ld);
    let mut ldwork = dim(big_work(b.nrows(), b.ncols(), c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut tol, mut info) = (0.0, 0);
    unsafe {
        ffi::sb10ud_(
            &mut n, &mut m, &mut np, &mut ncon, &mut nmeas, b.as_ptr_mut(), &mut lb, c.as_ptr_mut(), &mut lc,
            d.as_ptr_mut(), &mut ldd, tu.as_ptr_mut(), &mut ltu, ty.as_ptr_mut(), &mut lty, p.scalars.as_mut_ptr(),
            &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut info,
        )
    };
    Status::from_info(info)
}

fn sb10ud_clean(p: &mut Problem) {
    sb10_norm_clean(p, 0, false, true);
}

fn sb10ud_bad_ncon() -> Problem {
    let mut p = sb10ud_make(2, &mut crate::rng(0));
    p.ints[0] = 50;
    p
}

// ---- SB10RD: H-infinity controller.
// mats = [A, B, C, D, F, H, TU, TY, X, Y, AK, BK, CK, DK]; ints = [ncon, nmeas]; scalars = [gamma] ----

fn sb10rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m1, m2, np1, np2) = sb10_parts(rng);
    let (m, np) = (m1 + m2, np1 + np2);
    let mut d = random_mat(rng, np, m);
    for i in np1..np {
        for j in m1..m {
            d[(i, j)] *= 0.1;
        }
    }
    // Small X, Y keep Z = I - Y*X/gamma^2 invertible; gamma = 10 keeps the D11 tests admissible
    // most of the time, gamma = 0.5 sometimes makes them fail (INFO = 1 on both sides).
    let gamma = if rng.random_range(0..5) == 0 { 0.5 } else { 10.0 };
    let s = 1.0 / (n.max(1) as f64);
    Problem {
        mats: vec![
            random_mat(rng, n, n),
            random_mat(rng, n, m),
            random_mat(rng, np, n),
            d,
            random_mat(rng, m, n),
            random_mat(rng, n, np),
            well_cond(rng, m2),
            well_cond(rng, np2),
            sym(rng, n, s),
            sym(rng, n, s),
            Mat::zeros(n, n),
            Mat::zeros(n, np2),
            Mat::zeros(m2, n),
            Mat::zeros(m2, np2),
        ],
        ints: vec![m2 as i32, np2 as i32],
        scalars: vec![gamma],
    }
}

fn sb10rd_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas) = parts_of(p);
    let [a, b, c, d, f, h, tu, ty, x, y, ak, bk, ck, dk] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10rd(
        ncon, nmeas, p.scalars[0], a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), f.as_ref(), h.as_ref(), tu.as_ref(),
        ty.as_ref(), x.as_ref(), y.as_ref(),
    );
    if let Ok(o) = &r {
        ak.copy_from(&o.ak);
        bk.copy_from(&o.bk);
        ck.copy_from(&o.ck);
        dk.copy_from(&o.dk);
    }
    Status::from_result(&r)
}

fn sb10rd_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas) = (p.ints[0], p.ints[1]);
    let [a, b, c, d, f, h, tu, ty, x, y, ak, bk, ck, dk] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut np) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()));
    let mut lds = [&*a, &*b, &*c, &*d, &*f, &*h, &*tu, &*ty, &*x, &*y, &*ak, &*bk, &*ck, &*dk].map(ld);
    let [la, lb, lc, ldd, lf, lh, ltu, lty, lx, ly, lak, lbk, lck, ldk] = &mut lds;
    let mut iwork = vec![0i32; 2 * (a.nrows() + b.ncols() + c.nrows()) + 8];
    let mut ldwork = dim(big_work(a.nrows(), b.ncols(), c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    unsafe {
        ffi::sb10rd_(
            &mut n, &mut m, &mut np, &mut ncon, &mut nmeas, &mut p.scalars[0], a.as_ptr_mut(), la, b.as_ptr_mut(), lb,
            c.as_ptr_mut(), lc, d.as_ptr_mut(), ldd, f.as_ptr_mut(), lf, h.as_ptr_mut(), lh, tu.as_ptr_mut(), ltu,
            ty.as_ptr_mut(), lty, x.as_ptr_mut(), lx, y.as_ptr_mut(), ly, ak.as_ptr_mut(), lak, bk.as_ptr_mut(), lbk,
            ck.as_ptr_mut(), lck, dk.as_ptr_mut(), ldk, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info,
        )
    };
    Status::from_info(info)
}

/// GAMMA < 0.
fn sb10rd_bad_gamma() -> Problem {
    let mut p = sb10rd_make(2, &mut crate::rng(0));
    p.scalars[0] = -1.0;
    p
}

// ---- SB10TD: controller of the original system.
// mats = [D, TU, TY, AK, BK, CK, DK]; ints = [ncon, nmeas]; scalars = [rcond] ----

fn sb10td_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m1, m2, np1, np2) = sb10_parts(rng);
    let (m, np) = (m1 + m2, np1 + np2);
    let mut d = random_mat(rng, np, m);
    for i in np1..np {
        for j in m1..m {
            d[(i, j)] *= 0.1;
        }
    }
    Problem {
        mats: vec![
            d,
            well_cond(rng, m2),
            well_cond(rng, np2),
            random_mat(rng, n, n),
            random_mat(rng, n, np2),
            random_mat(rng, m2, n),
            random_mat(rng, m2, np2),
        ],
        ints: vec![m2 as i32, np2 as i32],
        scalars: vec![0.0],
    }
}

fn sb10td_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas) = parts_of(p);
    let [d, tu, ty, ak, bk, ck, dk] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10td(ncon, nmeas, d.as_ref(), tu.as_ref(), ty.as_ref(), ak.as_mut(), bk.as_mut(), ck.as_mut(), dk.as_mut(), 0.0);
    if let Ok(rc) = r {
        p.scalars[0] = rc;
    }
    Status::from_result(&r)
}

fn sb10td_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas) = (p.ints[0], p.ints[1]);
    let [d, tu, ty, ak, bk, ck, dk] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut np) = (dim(ak.nrows()), dim(d.ncols()), dim(d.nrows()));
    let mut lds = [&*d, &*tu, &*ty, &*ak, &*bk, &*ck, &*dk].map(ld);
    let [ldd, ltu, lty, lak, lbk, lck, ldk] = &mut lds;
    let mut iwork = vec![0i32; 2 * tu.nrows() + 8];
    let mut ldwork = dim(big_work(ak.nrows(), d.ncols(), d.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut tol, mut info) = (0.0, 0);
    unsafe {
        ffi::sb10td_(
            &mut n, &mut m, &mut np, &mut ncon, &mut nmeas, d.as_ptr_mut(), ldd, tu.as_ptr_mut(), ltu, ty.as_ptr_mut(),
            lty, ak.as_ptr_mut(), lak, bk.as_ptr_mut(), lbk, ck.as_ptr_mut(), lck, dk.as_ptr_mut(), ldk,
            &mut p.scalars[0], &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info,
        )
    };
    Status::from_info(info)
}

fn sb10td_bad_ncon() -> Problem {
    let mut p = sb10td_make(2, &mut crate::rng(0));
    p.ints[0] = 50;
    p
}

// ---- SB10WD: H2 controller.
// mats = [A, B, C, D, F, H, TU, TY, AK, BK, CK, DK]; ints = [ncon, nmeas] ----

fn sb10wd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m1, m2, np1, np2) = sb10_parts(rng);
    let (m, np) = (m1 + m2, np1 + np2);
    Problem {
        mats: vec![
            random_mat(rng, n, n),
            random_mat(rng, n, m),
            random_mat(rng, np, n),
            random_mat(rng, np, m),
            random_mat(rng, m2, n),
            random_mat(rng, n, np2),
            random_mat(rng, m2, m2),
            random_mat(rng, np2, np2),
            Mat::zeros(n, n),
            Mat::zeros(n, np2),
            Mat::zeros(m2, n),
            Mat::zeros(m2, np2),
        ],
        ints: vec![m2 as i32, np2 as i32],
        ..Default::default()
    }
}

fn sb10wd_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas) = parts_of(p);
    let [a, b, c, d, f, h, tu, ty, ak, bk, ck, dk] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10wd(ncon, nmeas, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), f.as_ref(), h.as_ref(), tu.as_ref(), ty.as_ref());
    if let Ok(o) = &r {
        ak.copy_from(&o.ak);
        bk.copy_from(&o.bk);
        ck.copy_from(&o.ck);
        dk.copy_from(&o.dk);
    }
    Status::from_result(&r)
}

fn sb10wd_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas) = (p.ints[0], p.ints[1]);
    let [a, b, c, d, f, h, tu, ty, ak, bk, ck, dk] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut np) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()));
    let mut lds = [&*a, &*b, &*c, &*d, &*f, &*h, &*tu, &*ty, &*ak, &*bk, &*ck, &*dk].map(ld);
    let [la, lb, lc, ldd, lf, lh, ltu, lty, lak, lbk, lck, ldk] = &mut lds;
    let mut info = 0;
    unsafe {
        ffi::sb10wd_(
            &mut n, &mut m, &mut np, &mut ncon, &mut nmeas, a.as_ptr_mut(), la, b.as_ptr_mut(), lb, c.as_ptr_mut(), lc,
            d.as_ptr_mut(), ldd, f.as_ptr_mut(), lf, h.as_ptr_mut(), lh, tu.as_ptr_mut(), ltu, ty.as_ptr_mut(), lty,
            ak.as_ptr_mut(), lak, bk.as_ptr_mut(), lbk, ck.as_ptr_mut(), lck, dk.as_ptr_mut(), ldk, &mut info,
        )
    };
    Status::from_info(info)
}

fn sb10wd_bad_ncon() -> Problem {
    let mut p = sb10wd_make(2, &mut crate::rng(0));
    p.ints[0] = 50;
    p
}

pub const CASES: &[Case] = &[
    Case { name: "sb08gd", make: sb08gd_make, rust: sb08gd_rust, fortran: sb08gd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sb08hd", make: sb08hd_make, rust: sb08hd_rust, fortran: sb08hd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sb08my", make: sb08y_make, rust: sb08my_rust, fortran: sb08my_fortran, sizes: &[8, 64], ..Case::DEFAULT },
    Case { name: "sb08ny", make: sb08y_make, rust: sb08ny_rust, fortran: sb08ny_fortran, sizes: &[8, 64], ..Case::DEFAULT },
    Case {
        name: "sb08md",
        sizes: POLY_SIZES,
        illegal: &[sb08d_bad_da],
        make: sb08md_make,
        rust: sb08md_rust,
        fortran: sb08md_fortran,
        tol_k: 1e4,
        ..Case::DEFAULT
    },
    Case {
        name: "sb08nd",
        sizes: POLY_SIZES,
        illegal: &[sb08d_bad_da],
        make: sb08nd_make,
        rust: sb08nd_rust,
        fortran: sb08nd_fortran,
        tol_k: 1e4,
        ..Case::DEFAULT
    },
    Case { name: "sb10jd", sizes: SVD_SIZES, make: sb10jd_make, rust: sb10jd_rust, fortran: sb10jd_fortran, clean: sb10jd_clean, tol_k: 1e3, ..Case::DEFAULT },
    Case { name: "sb10ld", sizes: SB10_SIZES, illegal: &[sb10ld_bad_ncon], make: sb10ld_make, rust: sb10ld_rust, fortran: sb10ld_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case {
        name: "sb10pd",
        sizes: SVD_SIZES,
        illegal: &[sb10pd_bad_ncon],
        make: sb10pd_make,
        rust: sb10pd_rust,
        fortran: sb10pd_fortran,
        clean: sb10pd_clean,
        tol_k: 64.0,
        ..Case::DEFAULT
    },
    Case { name: "sb10rd", sizes: SB10_SIZES, illegal: &[sb10rd_bad_gamma], make: sb10rd_make, rust: sb10rd_rust, fortran: sb10rd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sb10td", sizes: SB10_SIZES, illegal: &[sb10td_bad_ncon], make: sb10td_make, rust: sb10td_rust, fortran: sb10td_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case {
        name: "sb10ud",
        sizes: SB10_SIZES,
        illegal: &[sb10ud_bad_ncon],
        make: sb10ud_make,
        rust: sb10ud_rust,
        fortran: sb10ud_fortran,
        clean: sb10ud_clean,
        tol_k: 64.0,
        ..Case::DEFAULT
    },
    Case { name: "sb10wd", illegal: &[sb10wd_bad_ncon], make: sb10wd_make, rust: sb10wd_rust, fortran: sb10wd_fortran, tol_k: 16.0, ..Case::DEFAULT },
];
