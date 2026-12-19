//! Comparison cases for group g24: tc01od tc04ad tc05ad td03ay td05ad tf01md tf01mx tf01my tf01nd tf01od tf01pd tf01qd tf01rd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use faer::c64;
use rlicot::t::tc01::{Leri, tc01od};
use rlicot::t::tc04::tc04ad;
use rlicot::t::tc05::tc05ad;
use rlicot::t::td03::td03ay;
use rlicot::t::td05::{FreqUnit, OutputForm, td05ad};
use rlicot::t::tf01;

/// Sizes for the O(n^3) realization and the step-by-step simulations.
const MID_SIZES: &[usize] = &[8, 64, 256];
/// Sizes for TC04AD (LU, inverse and AB07MD on an order up to 3*n system).
const TC04_SIZES: &[usize] = &[4, 16, 64, 128];
/// Polynomial degrees for TD05AD.
const POLY_SIZES: &[usize] = &[4, 16, 64];

const LERI: [(Leri, u8); 2] = [(Leri::Left, b'L'), (Leri::Right, b'R')];

/// Purpose: Pack coefficient matrices into a Fortran (LD1, LD2, K) array.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
fn pack3(mats: &[Mat<f64>], ld1: usize, ld2: usize) -> Vec<f64> {
    let mut buf = vec![0.0; ld1 * ld2 * mats.len().max(1)];
    for (k, x) in mats.iter().enumerate() {
        for j in 0..x.ncols() {
            for i in 0..x.nrows() {
                buf[i + j * ld1 + k * ld1 * ld2] = x[(i, j)];
            }
        }
    }
    buf
}

/// Leading r-by-c part of slice k of a Fortran (LD1, LD2, K) array.
fn unpack3(buf: &[f64], ld1: usize, ld2: usize, k: usize, r: usize, c: usize) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| buf[i + j * ld1 + k * ld1 * ld2])
}

/// Leading r-by-c part of a column-major array with leading dimension ld.
fn lead(buf: &[f64], ld: usize, r: usize, c: usize) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| buf[i + j * ld])
}

fn usizes(v: &[i32]) -> Vec<usize> {
    v.iter().map(|&x| x as usize).collect()
}

/// Random (m, p) with max(m, p) = n, either way round.
fn mp_of(n: usize, rng: &mut SmallRng) -> (usize, usize) {
    let small = rng.random_range(1..=n.max(1));
    if rng.random_bool(0.5) { (n.max(1), small) } else { (small, n.max(1)) }
}

/// Square matrix with spectral radius well below 1, so simulations stay bounded.
fn stable_mat(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let s = 0.5 / (n.max(1) as f64).sqrt();
    Mat::from_fn(n, n, |_, _| s * rng.random_range(-1.0..1.0))
}

// ---- TC01OD: dual polynomial representation. ints = [leri, indlim, m, p]; mats = [P(0..K), Q(0..K)] ----

fn tc01od_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = mp_of(n, rng);
    let leri = rng.random_range(0..2);
    let porm = if leri == 0 { p } else { m };
    let k = rng.random_range(1..=4);
    let mut mats: Vec<Mat<f64>> = (0..k).map(|_| random_mat(rng, porm, porm)).collect();
    mats.extend((0..k).map(|_| random_mat(rng, p, m)));
    Problem { mats, ints: vec![leri, k as i32, m as i32, p as i32], ..Default::default() }
}

fn tc01od_bad_indlim() -> Problem {
    Problem { mats: vec![], ints: vec![0, 0, 2, 3], ..Default::default() }
}

fn tc01od_rust(p: &mut Problem) -> Status {
    let k = p.ints[1] as usize;
    let mut q = p.mats.split_off(k);
    let r = tc01od(pick(&LERI, p.ints[0]).0, &mut p.mats, &mut q);
    p.mats.extend(q);
    Status::from_result(&r)
}

fn tc01od_fortran(p: &mut Problem) -> Status {
    let leri = pick(&LERI, p.ints[0]).1;
    let (k, m, pp) = (p.ints[1] as usize, p.ints[2] as usize, p.ints[3] as usize);
    let porm = if leri == b'L' { pp } else { m };
    let l = m.max(pp).max(1);
    let mut pc = pack3(&p.mats[..k], l, l);
    let mut qc = pack3(&p.mats[k..], l, l);
    let (mut mi, mut pi, mut ki, mut ld, mut info) = (dim(m), dim(pp), dim(k), dim(l), 0);
    let mut ld2 = ld;
    let (mut lq1, mut lq2) = (ld, ld);
    unsafe {
        ffi::tc01od_(&leri, &mut mi, &mut pi, &mut ki, pc.as_mut_ptr(), &mut ld, &mut ld2, qc.as_mut_ptr(), &mut lq1, &mut lq2, &mut info, 1);
    }
    if info == 0 {
        for i in 0..k {
            p.mats[i] = unpack3(&pc, l, l, i, porm, porm);
            p.mats[k + i] = unpack3(&qc, l, l, i, m, pp);
        }
    }
    Status::from_info(info)
}

// ---- TC04AD: state-space realization of P(s), Q(s).
// ints = [leri, m, p, n_out, index(pwork)]; mats = [P(0..kp), Q(0..kp), A, B, C, D]; scalars = [rcond] ----

fn poly_fraction(n: usize, rng: &mut SmallRng, right_ok: bool) -> (i32, usize, usize, Vec<i32>, Vec<Mat<f64>>) {
    let (m, p) = mp_of(n, rng);
    let leri = if right_ok { rng.random_range(0..2) } else { 0 };
    let pwork = if leri == 0 { p } else { m };
    let index: Vec<i32> = (0..pwork).map(|_| rng.random_range(0..=3)).collect();
    let kp = *index.iter().max().unwrap() as usize + 1;
    // A diagonal shift keeps the leading coefficient P(0) well conditioned.
    let shift = 2.0 * (pwork as f64).sqrt();
    let mut mats: Vec<Mat<f64>> = (0..kp).map(|_| random_mat(rng, pwork, pwork)).collect();
    for i in 0..pwork {
        mats[0][(i, i)] += shift;
    }
    mats.extend((0..kp).map(|_| random_mat(rng, p, m)));
    (leri, m, p, index, mats)
}

fn tc04ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (leri, m, p, index, mut mats) = poly_fraction(n, rng, true);
    let nn = index.iter().sum::<i32>() as usize;
    mats.extend([Mat::zeros(nn, nn), Mat::zeros(nn, m), Mat::zeros(p, nn), Mat::zeros(p, m)]);
    let mut ints = vec![leri, m as i32, p as i32, 0];
    ints.extend(index);
    Problem { mats, ints, scalars: vec![0.0] }
}

fn tc04ad_rust(p: &mut Problem) -> Status {
    let (m, pp) = (p.ints[1] as usize, p.ints[2] as usize);
    let index = usizes(&p.ints[4..]);
    let kp = index.iter().max().unwrap() + 1;
    let r = tc04ad(pick(&LERI, p.ints[0]).0, m, pp, &index, &p.mats[..kp], &p.mats[kp..2 * kp]);
    if let Ok(o) = &r {
        p.ints[3] = o.n as i32;
        p.scalars[0] = o.rcond;
        p.mats.truncate(2 * kp);
        p.mats.extend([o.a.clone(), o.b.clone(), o.c.clone(), o.d.clone()]);
    }
    Status::from_result(&r)
}

fn tc04ad_fortran(p: &mut Problem) -> Status {
    let leri = pick(&LERI, p.ints[0]).1;
    let (m, pp) = (p.ints[1] as usize, p.ints[2] as usize);
    let mut index = p.ints[4..].to_vec();
    let kp = *index.iter().max().unwrap() as usize + 1;
    let mx = m.max(pp).max(1);
    index.resize(mx, 0);
    let nn: usize = p.ints[4..].iter().sum::<i32>() as usize;
    let ln = nn.max(1);
    // Local copies: the Fortran transposes the coefficients in place for LERI = 'R'.
    let mut pc = pack3(&p.mats[..kp], mx, mx);
    let mut qc = pack3(&p.mats[kp..2 * kp], mx, mx);
    let (mut a, mut b, mut c, mut d) = (vec![0.0; ln * ln], vec![0.0; ln * mx], vec![0.0; mx * ln], vec![0.0; mx * mx]);
    let mut iwork = vec![0i32; 2 * mx];
    let mut ldwork = dim(mx * (mx + 4));
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut mi, mut pi, mut l1, mut l2, mut q1, mut q2) = (dim(m), dim(pp), dim(mx), dim(mx), dim(mx), dim(mx));
    let (mut n_out, mut rcond, mut info) = (0, 0.0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (dim(ln), dim(ln), dim(mx), dim(mx));
    unsafe {
        ffi::tc04ad_(
            &leri, &mut mi, &mut pi, index.as_mut_ptr(), pc.as_mut_ptr(), &mut l1, &mut l2, qc.as_mut_ptr(), &mut q1, &mut q2,
            &mut n_out, &mut rcond, a.as_mut_ptr(), &mut lda, b.as_mut_ptr(), &mut ldb, c.as_mut_ptr(), &mut ldc,
            d.as_mut_ptr(), &mut ldd, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1,
        );
    }
    if info == 0 {
        p.ints[3] = n_out;
        p.scalars[0] = rcond;
        p.mats.truncate(2 * kp);
        p.mats.extend([lead(&a, ln, nn, nn), lead(&b, ln, nn, m), lead(&c, mx, pp, nn), lead(&d, mx, pp, m)]);
    }
    Status::from_info(info)
}

// ---- TC05AD: P, Q fraction at a complex point.
// ints = [leri, m, p, index(pwork)]; mats = [P(0..kp), Q(0..kp), Re T, Im T]; scalars = [sr, si, rcond] ----

/// Purpose: Inputs for TC05AD, left fractions only.
/// Rationale: For LERI = 'R' the reference TC05AD passes KPCOEF to TC01OD before
/// assigning it (KPCOEF = MAXIND + 1 comes later), so it transposes an undefined
/// number of coefficient slices and crashes; the right case cannot be compared.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
fn tc05ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (leri, m, p, index, mut mats) = poly_fraction(n, rng, false);
    mats.extend([Mat::zeros(p, m), Mat::zeros(p, m)]);
    let mut ints = vec![leri, m as i32, p as i32];
    ints.extend(index);
    // Frequency response points (0, omega), sometimes a general complex point.
    let sr = if rng.random_bool(0.5) { 0.0 } else { rng.random_range(-1.0..1.0) };
    Problem { mats, ints, scalars: vec![sr, rng.random_range(-2.0..2.0), 0.0] }
}

fn tc05ad_rust(p: &mut Problem) -> Status {
    let (m, pp) = (p.ints[1] as usize, p.ints[2] as usize);
    let index = usizes(&p.ints[3..]);
    let kp = index.iter().max().unwrap() + 1;
    let s = c64::new(p.scalars[0], p.scalars[1]);
    let r = tc05ad(pick(&LERI, p.ints[0]).0, m, pp, s, &index, &p.mats[..kp], &p.mats[kp..2 * kp]);
    if let Ok((rcond, t)) = &r {
        p.scalars[2] = *rcond;
        p.mats[2 * kp] = Mat::from_fn(pp, m, |i, j| t[(i, j)].re);
        p.mats[2 * kp + 1] = Mat::from_fn(pp, m, |i, j| t[(i, j)].im);
    }
    Status::from_result(&r)
}

fn tc05ad_fortran(p: &mut Problem) -> Status {
    let leri = pick(&LERI, p.ints[0]).1;
    let (m, pp) = (p.ints[1] as usize, p.ints[2] as usize);
    let mut index = p.ints[3..].to_vec();
    let kp = *index.iter().max().unwrap() as usize + 1;
    let mx = m.max(pp).max(1);
    index.resize(mx, 0);
    let mut pc = pack3(&p.mats[..kp], mx, mx);
    let mut qc = pack3(&p.mats[kp..2 * kp], mx, mx);
    let mut t = vec![[0.0f64; 2]; mx * mx];
    let mut iwork = vec![0i32; mx];
    let mut dwork = vec![0.0; 2 * mx];
    let mut zwork = vec![[0.0f64; 2]; mx * (mx + 2)];
    let mut sval = [p.scalars[0], p.scalars[1]];
    let (mut mi, mut pi, mut l1, mut l2, mut q1, mut q2, mut lt) = (dim(m), dim(pp), dim(mx), dim(mx), dim(mx), dim(mx), dim(mx));
    let (mut rcond, mut info) = (0.0, 0);
    unsafe {
        ffi::tc05ad_(
            &leri, &mut mi, &mut pi, &mut sval, index.as_mut_ptr(), pc.as_mut_ptr(), &mut l1, &mut l2, qc.as_mut_ptr(), &mut q1,
            &mut q2, &mut rcond, t.as_mut_ptr(), &mut lt, iwork.as_mut_ptr(), dwork.as_mut_ptr(), zwork.as_mut_ptr(), &mut info, 1,
        );
    }
    if info == 0 {
        p.scalars[2] = rcond;
        p.mats[2 * kp] = Mat::from_fn(pp, m, |i, j| t[i + j * mx][0]);
        p.mats[2 * kp + 1] = Mat::from_fn(pp, m, |i, j| t[i + j * mx][1]);
    }
    Status::from_info(info)
}

// ---- TD03AY: companion realization of diag(D(s))^-1 U(s).
// ints = index; mats = [DCOEFF, U(0..kmax), A, B, C, D] ----

fn td03ay_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (mwork, pwork) = mp_of(n, rng);
    let index: Vec<i32> = (0..pwork).map(|_| rng.random_range(0..=3)).collect();
    let kmax = *index.iter().max().unwrap() as usize + 1;
    let nn = index.iter().sum::<i32>() as usize;
    let mut dc = random_mat(rng, pwork, kmax);
    // Leading coefficients bounded away from zero: no overflow exit (INFO > 0).
    for i in 0..pwork {
        let v: f64 = rng.random_range(0.5..2.0);
        dc[(i, 0)] = if rng.random_bool(0.5) { v } else { -v };
    }
    let mut mats = vec![dc];
    mats.extend((0..kmax).map(|_| random_mat(rng, pwork, mwork)));
    mats.extend([Mat::zeros(nn, nn), Mat::zeros(nn, mwork), Mat::zeros(pwork, nn), Mat::zeros(pwork, mwork)]);
    Problem { mats, ints: index, ..Default::default() }
}

fn td03ay_rust(p: &mut Problem) -> Status {
    let index = usizes(&p.ints);
    let kmax = index.iter().max().unwrap() + 1;
    let r = td03ay(&index, p.mats[0].as_ref(), &p.mats[1..=kmax]);
    if let Ok(o) = &r {
        p.mats.truncate(kmax + 1);
        p.mats.extend([o.a.clone(), o.b.clone(), o.c.clone(), o.d.clone()]);
    }
    Status::from_result(&r)
}

fn td03ay_fortran(p: &mut Problem) -> Status {
    let mut index = p.ints.clone();
    let pwork = index.len();
    let kmax = *index.iter().max().unwrap() as usize + 1;
    let mwork = p.mats[1].ncols();
    let nn = p.ints.iter().sum::<i32>() as usize;
    let (ln, lp) = (nn.max(1), pwork.max(1));
    let mut uc = pack3(&p.mats[1..=kmax], lp, mwork.max(1));
    let (mut a, mut b, mut c, mut d) = (vec![0.0; ln * ln], vec![0.0; ln * mwork.max(1)], vec![0.0; lp * ln], vec![0.0; lp * mwork.max(1)]);
    let dc = &mut p.mats[0];
    let mut lddc = ld(dc);
    let (mut mw, mut pw, mut u1, mut u2, mut ni) = (dim(mwork), dim(pwork), dim(lp), dim(mwork.max(1)), dim(nn));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut info) = (dim(ln), dim(ln), dim(lp), dim(lp), 0);
    unsafe {
        ffi::td03ay_(
            &mut mw, &mut pw, index.as_mut_ptr(), dc.as_ptr_mut(), &mut lddc, uc.as_mut_ptr(), &mut u1, &mut u2, &mut ni,
            a.as_mut_ptr(), &mut lda, b.as_mut_ptr(), &mut ldb, c.as_mut_ptr(), &mut ldc, d.as_mut_ptr(), &mut ldd, &mut info,
        );
    }
    if info == 0 {
        p.mats.truncate(kmax + 1);
        p.mats.extend([lead(&a, ln, nn, nn), lead(&b, ln, nn, mwork), lead(&c, lp, pwork, nn), lead(&d, lp, pwork, mwork)]);
    }
    Status::from_info(info)
}

// ---- TD05AD: SISO frequency response. ints = [unitf, output]; mats = [a, b] (columns); scalars = [w, valr, vali] ----

const UNITF: [(FreqUnit, u8); 2] = [(FreqUnit::Radians, b'R'), (FreqUnit::Hertz, b'H')];
const OUTPUT: [(OutputForm, u8); 2] = [(OutputForm::Cartesian, b'C'), (OutputForm::Polar, b'P')];

fn td05ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let np1 = rng.random_range(1..=n + 1);
    let mp1 = rng.random_range(1..=n + 1);
    let mut a = random_mat(rng, np1, 1);
    let mut b = random_mat(rng, mp1, 1);
    // Leading zero coefficients exercise the jW**k factoring (IPHASE != 0).
    for v in [&mut a, &mut b] {
        let z = rng.random_range(0..=v.nrows().min(3)).min(v.nrows() - 1);
        for i in 0..z {
            v[(i, 0)] = 0.0;
        }
    }
    let w = rng.random_range(0.1..1.5) / (n as f64).sqrt().max(1.0);
    Problem {
        mats: vec![a, b],
        ints: vec![rng.random_range(0..2), rng.random_range(0..2)],
        scalars: vec![w, 0.0, 0.0],
    }
}

fn td05ad_bad_np1() -> Problem {
    Problem { mats: vec![Mat::zeros(0, 1), Mat::from_fn(2, 1, |_, _| 1.0)], ints: vec![0, 0], scalars: vec![1.0, 0.0, 0.0] }
}

fn td05ad_rust(p: &mut Problem) -> Status {
    let (a, b) = (p.mats[0].col_as_slice(0).to_vec(), p.mats[1].col_as_slice(0).to_vec());
    let r = td05ad(pick(&UNITF, p.ints[0]).0, pick(&OUTPUT, p.ints[1]).0, p.scalars[0], &a, &b);
    if let Ok((vr, vi)) = r {
        p.scalars[1] = vr;
        p.scalars[2] = vi;
    }
    Status::from_result(&r)
}

fn td05ad_fortran(p: &mut Problem) -> Status {
    let (u, o) = (pick(&UNITF, p.ints[0]).1, pick(&OUTPUT, p.ints[1]).1);
    let mut a = p.mats[0].col_as_slice(0).to_vec();
    let mut b = p.mats[1].col_as_slice(0).to_vec();
    let (mut np1, mut mp1, mut w) = (dim(a.len()), dim(b.len()), p.scalars[0]);
    a.push(0.0);
    b.push(0.0);
    let (mut vr, mut vi, mut info) = (0.0, 0.0, 0);
    unsafe { ffi::td05ad_(&u, &o, &mut np1, &mut mp1, &mut w, a.as_mut_ptr(), b.as_mut_ptr(), &mut vr, &mut vi, &mut info, 1, 1) };
    if info == 0 {
        p.scalars[1] = vr;
        p.scalars[2] = vi;
    }
    Status::from_info(info)
}

// ---- TF01MD: simulation, column-wise sequences. mats = [A, B, C, D, U, x, Y] ----

fn sim_make(n: usize, rng: &mut SmallRng, rows_u: bool) -> Problem {
    let (m, p, ny) = (n / 2 + 1, n / 3 + 1, n);
    let u = if rows_u { random_mat(rng, ny, m) } else { random_mat(rng, m, ny) };
    let y = if rows_u { Mat::zeros(ny, p) } else { Mat::zeros(p, ny) };
    Problem {
        mats: vec![stable_mat(rng, n), random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m), u, random_mat(rng, n, 1), y],
        ..Default::default()
    }
}

fn tf01md_make(n: usize, rng: &mut SmallRng) -> Problem {
    sim_make(n, rng, false)
}

/// M = 9 inputs but U has 8 rows: Rust shape error, Fortran LDU < M.
fn tf01md_bad_u() -> Problem {
    let mut p = sim_make(4, &mut crate::rng(1), false);
    p.mats[1] = Mat::zeros(4, 9);
    p.mats[3] = Mat::zeros(p.mats[2].nrows(), 9);
    p.mats[4] = Mat::zeros(8, 4);
    p
}

fn tf01md_rust(p: &mut Problem) -> Status {
    let [a, b, c, d, u, x, y] = &mut p.mats[..] else { unreachable!() };
    let r = tf01::tf01md(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x.col_mut(0));
    if let Ok(v) = &r {
        *y = v.clone();
    }
    Status::from_result(&r)
}

fn tf01md_fortran(p: &mut Problem) -> Status {
    let [a, b, c, d, u, x, y] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp, mut ny) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()), dim(u.ncols()));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldu, mut ldy, mut info) = (ld(a), ld(b), ld(c), ld(d), ld(u), ld(y), 0);
    let mut dwork = vec![0.0; a.nrows().max(1)];
    unsafe {
        ffi::tf01md_(
            &mut n, &mut m, &mut pp, &mut ny, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, u.as_ptr_mut(), &mut ldu, x.as_ptr_mut(), y.as_ptr_mut(), &mut ldy, dwork.as_mut_ptr(), &mut info,
        );
    }
    Status::from_info(info)
}

// ---- TF01MX: simulation with S = [A B; C D]. mats = [S, U, x, Y] ----

fn tf01mx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p, ny) = (rng.random_range(0..=n / 2), n / 3 + 1, n);
    let mut s = random_mat(rng, n + p, n + m);
    let a = stable_mat(rng, n);
    s.as_mut().submatrix_mut(0, 0, n, n).copy_from(&a);
    Problem { mats: vec![s, random_mat(rng, ny, m), random_mat(rng, n, 1), Mat::zeros(ny, p)], ints: vec![n as i32], ..Default::default() }
}

fn tf01mx_rust(p: &mut Problem) -> Status {
    let [s, u, x, y] = &mut p.mats[..] else { unreachable!() };
    let r = tf01::tf01mx(s.as_ref(), u.as_ref(), x.col_mut(0));
    if let Ok(v) = &r {
        *y = v.clone();
    }
    Status::from_result(&r)
}

fn tf01mx_fortran(p: &mut Problem) -> Status {
    let [s, u, x, y] = &mut p.mats[..] else { unreachable!() };
    let nn = x.nrows();
    let (m, pp, nyu) = (s.ncols() - nn, s.nrows() - nn, u.nrows());
    let (mut n, mut mi, mut pi, mut ny) = (dim(nn), dim(m), dim(pp), dim(nyu));
    let (mut lds, mut ldu, mut ldy, mut info) = (ld(s), ld(u), ld(y), 0);
    // Room for the blocked "large problem" path.
    let mut ldwork = dim((2 * nn + m + pp) * (nyu + 2));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tf01mx_(
            &mut n, &mut mi, &mut pi, &mut ny, s.as_ptr_mut(), &mut lds, u.as_ptr_mut(), &mut ldu, x.as_ptr_mut(), y.as_ptr_mut(),
            &mut ldy, dwork.as_mut_ptr(), &mut ldwork, &mut info,
        );
    }
    Status::from_info(info)
}

// ---- TF01MY: simulation, row-wise sequences. mats = [A, B, C, D, U, x, Y] ----

fn tf01my_make(n: usize, rng: &mut SmallRng) -> Problem {
    sim_make(n, rng, true)
}

/// NY = 9 steps but Y has 8 rows: Rust shape error, Fortran LDY < NY.
fn tf01my_bad_y() -> Problem {
    let mut p = sim_make(4, &mut crate::rng(2), true);
    let (m, pp) = (p.mats[1].ncols(), p.mats[2].nrows());
    p.mats[4] = Mat::zeros(9, m);
    p.mats[6] = Mat::zeros(8, pp);
    p
}

fn tf01my_rust(p: &mut Problem) -> Status {
    let [a, b, c, d, u, x, y] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tf01::tf01my(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x.col_mut(0), y.as_mut()))
}

fn tf01my_fortran(p: &mut Problem) -> Status {
    let [a, b, c, d, u, x, y] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp, mut ny) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()), dim(u.nrows()));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldu, mut ldy, mut info) = (ld(a), ld(b), ld(c), ld(d), ld(u), ld(y), 0);
    let mut ldwork = dim(a.nrows() * (u.nrows() + 2)).max(1);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tf01my_(
            &mut n, &mut m, &mut pp, &mut ny, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, u.as_ptr_mut(), &mut ldu, x.as_ptr_mut(), y.as_ptr_mut(), &mut ldy, dwork.as_mut_ptr(),
            &mut ldwork, &mut info,
        );
    }
    Status::from_info(info)
}

// ---- TF01ND: simulation with Hessenberg A. ints = [uplo]; mats = [A, B, C, D, U, x, Y] ----

fn tf01nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut p = sim_make(n, rng, false);
    p.ints = vec![rng.random_range(0..2)];
    p
}

/// P = 9 outputs but Y has 8 rows: Rust shape error, Fortran LDY < P.
fn tf01nd_bad_y() -> Problem {
    let mut p = sim_make(4, &mut crate::rng(3), false);
    let m = p.mats[1].ncols();
    p.mats[2] = Mat::zeros(9, 4);
    p.mats[3] = Mat::zeros(9, m);
    p.mats[6] = Mat::zeros(8, 4);
    p.ints = vec![0];
    p
}

fn tf01nd_rust(p: &mut Problem) -> Status {
    let uplo = pick(&UPLO, p.ints[0]).0;
    let [a, b, c, d, u, x, y] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tf01::tf01nd(uplo, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x.col_mut(0), y.as_mut()))
}

fn tf01nd_fortran(p: &mut Problem) -> Status {
    let uplo = pick(&UPLO, p.ints[0]).1;
    let [a, b, c, d, u, x, y] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp, mut ny) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()), dim(u.ncols()));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldu, mut ldy, mut info) = (ld(a), ld(b), ld(c), ld(d), ld(u), ld(y), 0);
    let mut dwork = vec![0.0; a.nrows().max(1)];
    unsafe {
        ffi::tf01nd_(
            &uplo, &mut n, &mut m, &mut pp, &mut ny, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, u.as_ptr_mut(), &mut ldu, x.as_ptr_mut(), y.as_ptr_mut(), &mut ldy, dwork.as_mut_ptr(),
            &mut info, 1,
        );
    }
    Status::from_info(info)
}

// ---- TF01OD / TF01PD: block Hankel / Toeplitz. ints = [nh2, nr, nc]; mats = [H, T] ----

fn hankel_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (nh1, nh2) = (rng.random_range(1..=3), rng.random_range(1..=3));
    let (nr, nc) = (n / 2 + 1, rng.random_range(1..=n / 2 + 1));
    Problem {
        mats: vec![random_mat(rng, nh1, (nr + nc - 1) * nh2), Mat::zeros(nh1 * nr, nh2 * nc)],
        ints: vec![nh2 as i32, nr as i32, nc as i32],
        ..Default::default()
    }
}

/// NH1*NR = 9 but T has 8 rows: Rust shape error, Fortran LDT < NH1*NR.
fn hankel_bad_t() -> Problem {
    Problem { mats: vec![Mat::zeros(1, 10), Mat::zeros(8, 2)], ints: vec![1, 9, 2], ..Default::default() }
}

type Block = fn(usize, usize, usize, faer::MatRef<'_, f64>, faer::MatMut<'_, f64>) -> rlicot::error::Result<()>;
type BlockF = unsafe extern "C" fn(*mut i32, *mut i32, *mut i32, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut i32);

fn hankel_rust(p: &mut Problem, f: Block) -> Status {
    let [h, t] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&f(p.ints[0] as usize, p.ints[1] as usize, p.ints[2] as usize, h.as_ref(), t.as_mut()))
}

fn hankel_fortran(p: &mut Problem, f: BlockF) -> Status {
    let [h, t] = &mut p.mats[..] else { unreachable!() };
    let (mut nh1, mut nh2, mut nr, mut nc) = (dim(h.nrows()), p.ints[0], p.ints[1], p.ints[2]);
    let (mut ldh, mut ldt, mut info) = (ld(h), ld(t), 0);
    unsafe { f(&mut nh1, &mut nh2, &mut nr, &mut nc, h.as_ptr_mut(), &mut ldh, t.as_ptr_mut(), &mut ldt, &mut info) };
    Status::from_info(info)
}

fn tf01od_rust(p: &mut Problem) -> Status {
    hankel_rust(p, tf01::tf01od)
}

fn tf01od_fortran(p: &mut Problem) -> Status {
    hankel_fortran(p, ffi::tf01od_)
}

fn tf01pd_rust(p: &mut Problem) -> Status {
    hankel_rust(p, tf01::tf01pd)
}

fn tf01pd_fortran(p: &mut Problem) -> Status {
    hankel_fortran(p, ffi::tf01pd_)
}

// ---- TF01QD: Markov parameters of an ARMA transfer matrix. ints = [nb, n, iord...]; mats = [AR, MA (columns), H] ----

fn tf01qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (nc, nb, nn) = (n / 4 + 1, rng.random_range(1..=3), n.max(4));
    // Orders >= 1: with IORD = 0 the Fortran reads MA(NL) of the next element and
    // its second loop writes N*NB columns past the element, beyond H.
    let iord: Vec<i32> = (0..nc * nb).map(|_| rng.random_range(1..=4)).collect();
    let na = iord.iter().sum::<i32>() as usize;
    // Small AR coefficients keep the recursion bounded.
    let ar = Mat::from_fn(na, 1, |_, _| 0.2 * rng.random_range(-1.0..1.0));
    let mut ints = vec![nb as i32, nn as i32];
    ints.extend(iord);
    Problem { mats: vec![ar, random_mat(rng, na, 1), Mat::zeros(nc, nn * nb)], ints, ..Default::default() }
}

fn tf01qd_rust(p: &mut Problem) -> Status {
    let iord = usizes(&p.ints[2..]);
    let [ar, ma, h] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tf01::tf01qd(p.ints[0] as usize, p.ints[1] as usize, &iord, ar.col_as_slice(0), ma.col_as_slice(0), h.as_mut()))
}

fn tf01qd_fortran(p: &mut Problem) -> Status {
    let mut iord = p.ints[2..].to_vec();
    let [ar, ma, h] = &mut p.mats[..] else { unreachable!() };
    let (mut nc, mut nb, mut nn) = (dim(h.nrows()), p.ints[0], p.ints[1]);
    let (mut ldh, mut info) = (ld(h), 0);
    let mut arv = ar.col_as_slice(0).to_vec();
    let mut mav = ma.col_as_slice(0).to_vec();
    arv.push(0.0);
    mav.push(0.0);
    unsafe { ffi::tf01qd_(&mut nc, &mut nb, &mut nn, iord.as_mut_ptr(), arv.as_mut_ptr(), mav.as_mut_ptr(), h.as_ptr_mut(), &mut ldh, &mut info) };
    Status::from_info(info)
}

// ---- TF01RD: Markov parameters C A^(k-1) B. ints = [n]; mats = [A, B, C, H] ----

fn tf01rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (nb, nc, steps) = (n / 2 + 1, n / 3 + 1, n.min(16));
    Problem {
        mats: vec![stable_mat(rng, n), random_mat(rng, n, nb), random_mat(rng, nc, n), Mat::zeros(nc, steps * nb)],
        ints: vec![steps as i32],
        ..Default::default()
    }
}

/// NC = 9 but H has 8 rows: Rust shape error, Fortran LDH < NC.
fn tf01rd_bad_h() -> Problem {
    Problem { mats: vec![Mat::zeros(2, 2), Mat::zeros(2, 1), Mat::zeros(9, 2), Mat::zeros(8, 1)], ints: vec![1], ..Default::default() }
}

fn tf01rd_rust(p: &mut Problem) -> Status {
    let [a, b, c, h] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&tf01::tf01rd(p.ints[0] as usize, a.as_ref(), b.as_ref(), c.as_ref(), h.as_mut()))
}

fn tf01rd_fortran(p: &mut Problem) -> Status {
    let [a, b, c, h] = &mut p.mats[..] else { unreachable!() };
    let (mut na, mut nb, mut nc, mut nn) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()), p.ints[0]);
    let (mut lda, mut ldb, mut ldc, mut ldh, mut info) = (ld(a), ld(b), ld(c), ld(h), 0);
    let mut ldwork = dim((2 * a.nrows() * c.nrows()).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::tf01rd_(
            &mut na, &mut nb, &mut nc, &mut nn, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            h.as_ptr_mut(), &mut ldh, dwork.as_mut_ptr(), &mut ldwork, &mut info,
        );
    }
    Status::from_info(info)
}

/// Purpose: Cases for the TC/TD/TF chapter routines of group g24.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
/// Reference: Req: SRS-VERIF-002, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "tc01od", illegal: &[tc01od_bad_indlim as fn() -> Problem], make: tc01od_make, rust: tc01od_rust, fortran: tc01od_fortran, bitwise: true, ..Case::DEFAULT },
    // Uses inv(P(0)); P(0) is diagonally shifted so it is well conditioned.
    Case { name: "tc04ad", sizes: TC04_SIZES, make: tc04ad_make, rust: tc04ad_rust, fortran: tc04ad_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "tc05ad", sizes: MID_SIZES, make: tc05ad_make, rust: tc05ad_rust, fortran: tc05ad_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "td03ay", make: td03ay_make, rust: td03ay_rust, fortran: td03ay_fortran, ..Case::DEFAULT },
    Case { name: "td05ad", sizes: POLY_SIZES, illegal: &[td05ad_bad_np1 as fn() -> Problem], make: td05ad_make, rust: td05ad_rust, fortran: td05ad_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "tf01md", sizes: MID_SIZES, illegal: &[tf01md_bad_u as fn() -> Problem], make: tf01md_make, rust: tf01md_rust, fortran: tf01md_fortran, ..Case::DEFAULT },
    Case { name: "tf01mx", sizes: MID_SIZES, make: tf01mx_make, rust: tf01mx_rust, fortran: tf01mx_fortran, ..Case::DEFAULT },
    Case { name: "tf01my", sizes: MID_SIZES, illegal: &[tf01my_bad_y as fn() -> Problem], make: tf01my_make, rust: tf01my_rust, fortran: tf01my_fortran, ..Case::DEFAULT },
    Case { name: "tf01nd", sizes: MID_SIZES, illegal: &[tf01nd_bad_y as fn() -> Problem], make: tf01nd_make, rust: tf01nd_rust, fortran: tf01nd_fortran, ..Case::DEFAULT },
    Case { name: "tf01od", illegal: &[hankel_bad_t as fn() -> Problem], make: hankel_make, rust: tf01od_rust, fortran: tf01od_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "tf01pd", illegal: &[hankel_bad_t as fn() -> Problem], make: hankel_make, rust: tf01pd_rust, fortran: tf01pd_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "tf01qd", make: tf01qd_make, rust: tf01qd_rust, fortran: tf01qd_fortran, ..Case::DEFAULT },
    Case { name: "tf01rd", sizes: MID_SIZES, illegal: &[tf01rd_bad_h as fn() -> Problem], make: tf01rd_make, rust: tf01rd_rust, fortran: tf01rd_fortran, ..Case::DEFAULT },
];
