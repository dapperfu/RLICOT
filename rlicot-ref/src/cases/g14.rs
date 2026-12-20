//! Comparison cases for group g14: mc03md mc03nx mc03ny md03ad md03ba md03bd md03bf md03bx.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use core::ffi::c_void;
use faer::{ColMut, MatMut, MatRef};
use rlicot::m::mb02::Stor;
use rlicot::m::{mc03, md03};
use crate::rng;
type Res<T> = Result<T, rlicot::Error>;

/// MC03NX output is dp*mp-by-((dp-1)*mp+np); keep the largest a few thousand square.
const PENCIL_SIZES: &[usize] = &[4, 16, 64, 256];
/// Pivoted QR of an m-by-n Jacobian (BLAS-2 heavy column pivoting).
const QR_SIZES: &[usize] = &[8, 64, 256, 512];
/// MC03NY: triangular solves and products over a staircase of blocks.
const STAIR_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "mc03md", illegal: &[mc03md_bad_p3 as fn() -> Problem], make: mc03md_make, rust: mc03md_rust, fortran: mc03md_fortran, clean: mc03md_clean, ..Case::DEFAULT },
    Case { name: "mc03nx", sizes: PENCIL_SIZES, make: mc03nx_make, rust: mc03nx_rust, fortran: mc03nx_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "mc03ny", sizes: STAIR_SIZES, illegal: &[mc03ny_bad_a as fn() -> Problem], make: mc03ny_make, rust: mc03ny_rust, fortran: mc03ny_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "md03bx", sizes: QR_SIZES, illegal: &[md03bx_bad_fnorm as fn() -> Problem], make: md03bx_make, rust: md03bx_rust, fortran: md03bx_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "md03ba", sizes: QR_SIZES, make: md03bx_make, rust: md03ba_rust, fortran: md03ba_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "md03bf", sizes: SCALAR_SIZES, make: md03bf_make, rust: md03bf_rust, fortran: md03bf_fortran, tol_k: 4.0, ..Case::DEFAULT },
    Case { name: "md03bd", sizes: SCALAR_SIZES, illegal: &[md03bd_bad_factor as fn() -> Problem], make: md03bd_make, rust: md03bd_rust, fortran: md03bd_fortran, tol_k: 1e6, ..Case::DEFAULT },
    Case { name: "md03ad", sizes: SCALAR_SIZES, illegal: &[md03ad_bad_n as fn() -> Problem], make: md03ad_make, rust: md03ad_rust, fortran: md03ad_fortran, clean: md03ad_clean, tol_k: 1e6, ..Case::DEFAULT },
];

// ---- MC03MD: P3 := P1*P2 + alpha*P3 on polynomial matrices ----
// A polynomial of degree d with r-by-c coefficients is one r-by-(c*(d+1)) matrix,
// coefficient k in columns k*c..(k+1)*c: with LD = column stride this is exactly the
// Fortran P(LDP1, LDP2 = c, d+1) array.
// mats = [P1, P2, P3]; ints = [rp1, cp1, cp2, dp1, dp2, dp3]; scalars = [alpha].

fn coeffs(a: &Mat<f64>, c: usize, d: i32) -> Vec<MatRef<'_, f64>> {
    (0..(d + 1) as usize).map(|k| a.as_ref().submatrix(0, k * c, a.nrows(), c)).collect()
}

fn mc03md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (rp1, cp1, cp2) = (n, n / 2 + rng.random_range(0..2), n + 1);
    let (dp1, dp2, dp3) = (rng.random_range(-1..4), rng.random_range(-1..4), rng.random_range(-1..6));
    let n3 = (dp1 + dp2).max(dp3) + 1;
    let mut p3 = random_mat(rng, rp1, cp2 * n3 as usize);
    // Zero the leading coefficient of P3 sometimes, so trailing-zero stripping is exercised.
    if dp3 >= 0 && rng.random_bool(0.3) {
        for j in 0..cp2 {
            for i in 0..rp1 {
                p3[(i, dp3 as usize * cp2 + j)] = 0.0;
            }
        }
    }
    Problem {
        mats: vec![
            random_mat(rng, rp1, cp1 * (dp1 + 1) as usize),
            random_mat(rng, cp1, cp2 * (dp2 + 1) as usize),
            p3,
        ],
        scalars: vec![coef(rng)],
        ints: vec![rp1 as i32, cp1 as i32, cp2 as i32, dp1, dp2, dp3],
    }
}

fn mc03md_rust(p: &mut Problem) -> Status {
    let [rp1, cp1, cp2, dp1, dp2, dp3] = p.ints[..] else { unreachable!() };
    let (rp1, cp1, cp2) = (rp1 as usize, cp1 as usize, cp2 as usize);
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let mut p3: Vec<Mat<f64>> = coeffs(c, cp2, dp3).iter().map(|m| m.to_owned()).collect();
    let r = mc03::mc03md(rp1, cp1, cp2, p.scalars[0], &coeffs(a, cp1, dp1), &coeffs(b, cp2, dp2), &mut p3);
    if r.is_ok() {
        for (k, m) in p3.iter().enumerate() {
            c.as_mut().submatrix_mut(0, k * cp2, rp1, cp2).copy_from(m);
        }
        p.ints[5] = p3.len() as i32 - 1;
    }
    Status::from_result(&r)
}

fn mc03md_fortran(p: &mut Problem) -> Status {
    let [mut rp1, mut cp1, mut cp2, mut dp1, mut dp2, mut dp3] = p.ints[..] else { unreachable!() };
    let mut alpha = p.scalars[0];
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let (mut l11, mut l12, mut l21, mut l22) = (ld(a), cp1.max(1), ld(b), cp2.max(1));
    let (mut l31, mut l32) = (ld(c), cp2.max(1));
    let mut dwork = vec![0.0; (cp1 as usize).max(1)];
    let mut info = 0;
    unsafe {
        ffi::mc03md_(&mut rp1, &mut cp1, &mut cp2, &mut dp1, &mut dp2, &mut dp3, &mut alpha,
            a.as_ptr_mut(), &mut l11, &mut l12, b.as_ptr_mut(), &mut l21, &mut l22,
            c.as_ptr_mut(), &mut l31, &mut l32, dwork.as_mut_ptr(), &mut info);
    }
    if info == 0 {
        p.ints[5] = dp3;
    }
    Status::from_info(info)
}

/// Only coefficients 0..=dp3 of P3 are the result.
fn mc03md_clean(p: &mut Problem) {
    let (cp2, dp3) = (p.ints[2] as usize, p.ints[5]);
    let c = &mut p.mats[2];
    for j in ((dp3 + 1) as usize * cp2)..c.ncols() {
        for i in 0..c.nrows() {
            c[(i, j)] = 0.0;
        }
    }
}

/// RP1 = 9 but P3 has 8 rows: Rust rejects the P3 shape, Fortran LDP31 < RP1 (INFO = -15).
fn mc03md_bad_p3() -> Problem {
    let mut r = rng(7);
    Problem {
        mats: vec![random_mat(&mut r, 9, 2), random_mat(&mut r, 2, 3), random_mat(&mut r, 8, 6)],
        scalars: vec![1.0],
        ints: vec![9, 2, 3, 0, 0, 1],
    }
}

// ---- MC03NX: pencil of a polynomial matrix. mats = [P (mp x np*(dp+1)), A, E]; ints = [mp, np, dp] ----

fn mc03nx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (mp, np, dp) = (n.max(1), n / 2 + rng.random_range(1..3), rng.random_range(1..4usize));
    let (h1, he) = (dp * mp, (dp - 1) * mp + np);
    Problem {
        mats: vec![random_mat(rng, mp, np * (dp + 1)), Mat::zeros(h1, he), Mat::zeros(h1, he)],
        ints: vec![mp as i32, np as i32, dp as i32],
        ..Default::default()
    }
}

fn mc03nx_rust(p: &mut Problem) -> Status {
    let (mp, np, dp) = (p.ints[0] as usize, p.ints[1] as usize, p.ints[2]);
    let r = mc03::mc03nx(mp, np, &coeffs(&p.mats[0], np, dp));
    if let Ok((a, e)) = &r {
        p.mats[1] = a.clone();
        p.mats[2] = e.clone();
    }
    Status::from_result(&r)
}

fn mc03nx_fortran(p: &mut Problem) -> Status {
    let [mut mp, mut np, mut dp] = p.ints[..] else { unreachable!() };
    let [pm, a, e] = &mut p.mats[..] else { unreachable!() };
    let (mut l1, mut l2, mut lda, mut lde) = (ld(pm), np.max(1), ld(a), ld(e));
    unsafe {
        ffi::mc03nx_(&mut mp, &mut np, &mut dp, pm.as_ptr_mut(), &mut l1, &mut l2, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde);
    }
    Status::Ok
}

// ---- MC03NY: nullspace basis of a staircase pencil ----
// mats = [A, E, VEPS]; ints = [nblcks, mu(1..), nu(1..)].

fn mc03ny_make(n: usize, rng: &mut SmallRng) -> Problem {
    // mu(1) >= nu(1) >= mu(2) >= nu(2) >= ..., all nu > 0 except possibly the last,
    // as MB04VD delivers them.
    let nblcks = rng.random_range(1..=4usize);
    let mut top = n.max(2);
    let (mut mu, mut nu) = (Vec::new(), Vec::new());
    for k in 0..nblcks {
        let m = rng.random_range(top.div_ceil(2)..=top).max(1);
        let lo = if k + 1 == nblcks && k > 0 { 0 } else { 1 }; // NRA = 0 is a quick return (see report)
        let v = rng.random_range(lo..=m.saturating_sub(1).max(lo));
        mu.push(m);
        nu.push(v);
        top = v.max(1);
        if v == 0 {
            break;
        }
    }
    let nblcks = mu.len();
    let (nra, nca): (usize, usize) = (nu.iter().sum(), mu.iter().sum());
    let mut a = random_mat(rng, nra, nca);
    let e = random_mat(rng, nra, nca);
    // Diagonal block i of A: rows ar.., columns cm(i)-nu(i).., nu(i)-square upper
    // triangular; make it well conditioned. ~1 in 10 inputs gets a zero pivot (INFO > 0).
    let (mut ar, mut cm) = (0, 0);
    let singular = rng.random_bool(0.1);
    for i in 0..nblcks {
        cm += mu[i];
        let ac = cm - nu[i];
        for d in 0..nu[i] {
            let x = &mut a[(ar + d, ac + d)];
            *x = x.signum() * (2.0 + x.abs());
        }
        if singular && i + 1 < nblcks && nu[i] > 0 {
            a[(ar, ac)] = 0.0;
        }
        ar += nu[i];
    }
    let ncv: usize = (0..nblcks).map(|i| (i + 1) * (mu[i] - nu[i])).sum();
    let mut ints = vec![nblcks as i32];
    ints.extend(mu.iter().map(|&x| x as i32));
    ints.extend(nu.iter().map(|&x| x as i32));
    Problem { mats: vec![a, e, Mat::zeros(nca, ncv)], ints, ..Default::default() }
}

fn mc03ny_blocks(p: &Problem) -> (Vec<usize>, Vec<usize>) {
    let k = p.ints[0] as usize;
    let f = |s: &[i32]| s.iter().map(|&x| x as usize).collect();
    (f(&p.ints[1..1 + k]), f(&p.ints[1 + k..1 + 2 * k]))
}

/// On exit A and E hold no useful information, so only VEPS (and the status) is compared.
fn mc03ny_rust(p: &mut Problem) -> Status {
    let (mu, nu) = mc03ny_blocks(p);
    let [a, e, v] = &mut p.mats[..] else { unreachable!() };
    let r = mc03::mc03ny(a.as_mut(), e.as_mut(), &mu, &nu);
    if let Ok(veps) = &r {
        *v = veps.clone();
    }
    p.mats.truncate(3);
    p.mats.drain(0..2);
    Status::from_result(&r)
}

fn mc03ny_fortran(p: &mut Problem) -> Status {
    let (mu, nu) = mc03ny_blocks(p);
    let mut imuk: Vec<i32> = mu.iter().map(|&x| x as i32).collect();
    let mut inuk: Vec<i32> = nu.iter().map(|&x| x as i32).collect();
    let (mut nblcks, mut nra) = (p.ints[0], nu.iter().sum::<usize>() as i32);
    let [a, e, v] = &mut p.mats[..] else { unreachable!() };
    let mut nca = dim(a.ncols());
    let (mut lda, mut lde, mut ldv, mut info) = (ld(a), ld(e), ld(v).max(nca), 0);
    let mut veps = vec![0.0; (ldv as usize) * v.ncols().max(1)];
    unsafe {
        ffi::mc03ny_(&mut nblcks, &mut nra, &mut nca, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde,
            imuk.as_mut_ptr(), inuk.as_mut_ptr(), veps.as_mut_ptr(), &mut ldv, &mut info);
    }
    if info == 0 {
        let l = ldv as usize;
        *v = Mat::from_fn(v.nrows(), v.ncols(), |i, j| veps[i + j * l]);
    }
    p.mats.drain(0..2);
    Status::from_info(info)
}

/// NRA = 9 but A has 8 rows: Rust rejects E's shape against A, Fortran LDA < NRA (INFO = -5).
fn mc03ny_bad_a() -> Problem {
    let mut r = rng(11);
    Problem { mats: vec![random_mat(&mut r, 8, 12), random_mat(&mut r, 9, 12), Mat::zeros(12, 3)], ints: vec![1, 12, 9], ..Default::default() }
}

// ---- MD03BX / MD03BA: pivoted QR of a Jacobian ----
// mats = [J (m x n), e (m x 1), R (n x n), jnorms (n x 1)]; scalars = [fnorm, gnorm]; ints = ipvt (1-based).

fn md03bx_make(n: usize, rng: &mut SmallRng) -> Problem {
    // ~1 in 10: the M = 1 special case (n = 1).
    let (m, n) = if rng.random_bool(0.1) { (1, 1) } else { (n + n / 2 + rng.random_range(0..3), n) };
    let mut e = random_mat(rng, m, 1);
    if rng.random_bool(0.1) {
        e.fill(0.0);
    }
    let fnorm = e.norm_l2();
    Problem {
        mats: vec![random_mat(rng, m, n), e, Mat::zeros(n, n), Mat::zeros(n, 1)],
        scalars: vec![fnorm, 0.0],
        ints: vec![0; n],
    }
}

fn md03bx_store(p: &mut Problem, out: md03::Md03bxOut) {
    p.mats[2] = out.r;
    for (k, v) in out.jnorms.iter().enumerate() {
        p.mats[3][(k, 0)] = *v;
    }
    p.scalars[1] = out.gnorm;
    p.ints = out.ipvt.iter().map(|&i| i as i32 + 1).collect();
    p.mats.remove(0); // J is overwritten by R in a different layout; R is compared instead.
}

fn md03bx_rust_with(p: &mut Problem, f: fn(f64, MatRef<'_, f64>, ColMut<'_, f64>) -> Res<md03::Md03bxOut>) -> Status {
    let fnorm = p.scalars[0];
    let [j, e, ..] = &mut p.mats[..] else { unreachable!() };
    let r = f(fnorm, j.as_ref(), e.col_mut(0));
    let s = Status::from_result(&r);
    match r {
        Ok(out) => md03bx_store(p, out),
        Err(_) => {
            p.mats.remove(0);
        }
    }
    s
}

fn md03bx_rust(p: &mut Problem) -> Status {
    md03bx_rust_with(p, md03::md03bx)
}

fn md03ba_rust(p: &mut Problem) -> Status {
    md03bx_rust_with(p, md03::md03ba)
}

/// Shared Fortran call; `ba` selects MD03BA (IPAR(1) = M) instead of MD03BX.
fn md03bx_fortran_with(p: &mut Problem, ba: bool) -> Status {
    let mut fnorm = p.scalars[0];
    let [j, e, r, jn] = &mut p.mats[..] else { unreachable!() };
    let (m, n) = (j.nrows(), j.ncols());
    let (mut mm, mut nn, mut ldj, mut info, mut gnorm) = (dim(m), dim(n), ld(j), 0, 0.0);
    let mut ipvt = vec![0i32; n.max(1)];
    let mut ldwork = dim((m + n + 2) * 66);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut ipar = [dim(m)];
    let mut lipar = 1;
    unsafe {
        if ba {
            ffi::md03ba_(&mut nn, ipar.as_mut_ptr(), &mut lipar, &mut fnorm, j.as_ptr_mut(), &mut ldj, e.as_ptr_mut(),
                jn.as_ptr_mut(), &mut gnorm, ipvt.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info);
        } else {
            ffi::md03bx_(&mut mm, &mut nn, &mut fnorm, j.as_ptr_mut(), &mut ldj, e.as_ptr_mut(),
                jn.as_ptr_mut(), &mut gnorm, ipvt.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info);
        }
    }
    if info == 0 {
        // R is returned in J with leading dimension LDJ (on exit, max(1, N)); zero below the diagonal.
        let (l, ptr) = (ldj as usize, j.as_ptr());
        *r = Mat::from_fn(n, n, |i, k| if i <= k { unsafe { *ptr.add(i + k * l) } } else { 0.0 });
        p.scalars[1] = gnorm;
        p.ints = ipvt[..n].to_vec();
    }
    p.mats.remove(0);
    Status::from_info(info)
}

fn md03bx_fortran(p: &mut Problem) -> Status {
    md03bx_fortran_with(p, false)
}

fn md03ba_fortran(p: &mut Problem) -> Status {
    md03bx_fortran_with(p, true)
}

/// FNORM < 0 is rejected by both (Fortran INFO = -3).
fn md03bx_bad_fnorm() -> Problem {
    let mut p = md03bx_make(4, &mut rng(3));
    p.scalars[0] = -1.0;
    p
}

// ---- MD03BF: the MD03BD example FCN (m = 15, n = 3) ----
// mats = [x (3x1), e (15x1), J (15x3)]; ints = [iflag, m, n, ldj, ipar(1..5), nfevl].

fn md03bf_make(_: usize, rng: &mut SmallRng) -> Problem {
    let iflag = rng.random_range(1..4);
    let (m, n) = if iflag == 3 { (rng.random_range(3..40), rng.random_range(0..4)) } else { (15, 3) };
    let x = Mat::from_fn(3, 1, |_, _| rng.random_range(0.5..1.5));
    Problem {
        mats: vec![x, random_mat(rng, 15, 1), random_mat(rng, 15, 3)],
        ints: vec![iflag, m, n, 0, 0, 0, 0, 0, 0, -7],
        ..Default::default()
    }
}

fn md03bf_rust(p: &mut Problem) -> Status {
    let (iflag, m, n) = (p.ints[0], p.ints[1] as usize, p.ints[2] as usize);
    let [x, e, j] = &mut p.mats[..] else { unreachable!() };
    let r = md03::md03bf(iflag, m, n, x.col_as_slice(0), e.col_as_slice_mut(0), j.as_mut());
    match &r {
        Ok(md03::Md03bfOut::Jacobian { nfevl }) => p.ints[9] = *nfevl as i32,
        Ok(md03::Md03bfOut::Sizes { ldj, ipar }) => {
            p.ints[3] = *ldj as i32;
            for (k, v) in ipar.iter().enumerate() {
                p.ints[4 + k] = *v as i32;
            }
        }
        _ => {}
    }
    Status::from_result(&r)
}

fn md03bf_fortran(p: &mut Problem) -> Status {
    let (mut iflag, mut m, mut n) = (p.ints[0], p.ints[1], p.ints[2]);
    let mut ipar = [0i32; 5];
    let (mut lipar, mut nfevl, mut info, mut one, mut ldwork) = (5, p.ints[9], 0, 1, 1);
    let (mut dpar1, mut dpar2, mut dwork) = ([0.0], [0.0], [0.0]);
    let [x, e, j] = &mut p.mats[..] else { unreachable!() };
    let mut ldj = ld(j);
    let mut one2 = 1;
    unsafe {
        ffi::md03bf_(&mut iflag, &mut m, &mut n, ipar.as_mut_ptr(), &mut lipar, dpar1.as_mut_ptr(), &mut one,
            dpar2.as_mut_ptr(), &mut one2, x.as_ptr_mut(), &mut nfevl, e.as_ptr_mut(), j.as_ptr_mut(), &mut ldj,
            dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    if p.ints[0] == 3 {
        p.ints[3] = ldj;
        p.ints[4..9].copy_from_slice(&ipar);
    }
    p.ints[9] = nfevl;
    Status::from_info(info)
}

// ---- MD03BD: Levenberg-Marquardt driver on the MD03BF example problem ----
// Fortran: FCN = MD03BF, QRFACT = MD03BA, LMPARM = MD03BB.
// Rust: md03bf, md03ba, and (MD03BB/MD03BY are not ported) the Fortran MD03BB called from
// the lmparm callback, so this case checks the driver logic and the Rust FCN/QRFACT.
// ints = [xinit, scale, cond, seed(4), | nfev, njev, iwarn, iter, ipvt(3), rank];
// scalars = [factor, ftol, xtol, gtol, tol, | fnorm, par]; mats = [x (3x1), diag (3x1), e (15x1)].

const MD03_M: usize = 15;
const MD03_N: usize = 3;

fn md03bd_make(_: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = vec![rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2)];
    ints.extend((0..4).map(|_| rng.random_range(0..4096)));
    ints.extend([0; 8]);
    let tolr = |rng: &mut SmallRng| if rng.random_bool(0.5) { -1.0 } else { 10f64.powi(rng.random_range(-8..-4)) };
    let scalars = vec![
        [100.0, 1.0, 0.1][rng.random_range(0..3)],
        tolr(rng),
        tolr(rng),
        tolr(rng),
        tolr(rng),
        0.0,
        0.0,
    ];
    let x = Mat::from_fn(MD03_N, 1, |_, _| rng.random_range(0.5..1.5));
    let diag = Mat::from_fn(MD03_N, 1, |_, _| rng.random_range(0.5..2.0));
    Problem { mats: vec![x, diag, Mat::zeros(MD03_M, 1)], scalars, ints }
}

/// The Rust side of the MD03BD example: md03bf, md03ba and the Fortran MD03BB.
struct Md03bdRef;

impl md03::Md03bdProblem for Md03bdRef {
    fn jac_shape(&self, m: usize, n: usize) -> (usize, usize) {
        (m, n)
    }
    fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Res<i32> {
        md03::md03bf(1, MD03_M, MD03_N, x, e, Mat::<f64>::zeros(0, 0).as_mut())?;
        Ok(0)
    }
    fn jac(&mut self, x: &[f64], _e: &[f64], j: MatMut<'_, f64>) -> Res<(i32, usize)> {
        md03::md03bf(2, MD03_M, MD03_N, x, &mut [], j)?;
        Ok((0, 0))
    }
    fn qrfact(&mut self, fnorm: f64, mut j: MatMut<'_, f64>, e: &mut [f64], jnorms: &mut [f64], ipvt: &mut [usize]) -> Res<f64> {
        let out = md03::md03ba(fnorm, j.as_ref(), ColMut::from_slice_mut(e))?;
        let n = out.r.ncols();
        j.as_mut().submatrix_mut(0, 0, n, n).copy_from(&out.r);
        jnorms.copy_from_slice(&out.jnorms);
        for (d, s) in ipvt.iter_mut().zip(&out.ipvt) {
            *d = s + 1;
        }
        Ok(out.gnorm)
    }
    fn lmparm(
        &mut self,
        cond: md03::Md03Cond,
        j: MatMut<'_, f64>,
        ipvt: &[usize],
        diag: &[f64],
        qtb: &[f64],
        delta: f64,
        par: &mut f64,
        ranks: &mut Vec<usize>,
        x: &mut [f64],
        rx: &mut [f64],
        tol: f64,
    ) -> Res<()> {
        let c = if cond == md03::Md03Cond::Estimate { b'E' } else { b'N' };
        let n = x.len();
        let mut ip: Vec<i32> = ipvt.iter().map(|&v| v as i32).collect();
        ranks.resize(1, 0);
        let mut rk = [ranks[0] as i32];
        let (mut nn, mut lipar, mut ldr, mut info) = (dim(n), 0, dim(j.col_stride() as usize), 0);
        let mut ipar = [0i32];
        let (mut diag, mut qtb, mut delta, mut tol) = (diag.to_vec(), qtb.to_vec(), delta, tol);
        let mut ldwork = dim(4 * n + 1);
        let mut dwork = vec![0.0; ldwork as usize];
        unsafe {
            ffi::md03bb_(&c, &mut nn, ipar.as_mut_ptr(), &mut lipar, j.as_ptr_mut(), &mut ldr, ip.as_mut_ptr(),
                diag.as_mut_ptr(), qtb.as_mut_ptr(), &mut delta, par, rk.as_mut_ptr(), x.as_mut_ptr(), rx.as_mut_ptr(),
                &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
        }
        ranks[0] = rk[0] as usize;
        if info != 0 {
            return Err(rlicot::Error::Computation { info, reason: "MD03BB" });
        }
        Ok(())
    }
}

const XINIT: [u8; 2] = [b'G', b'R'];
const MD_SCALE: [(md03::Md03Scale, u8); 2] = [(md03::Md03Scale::Internal, b'I'), (md03::Md03Scale::Specified, b'S')];
const MD_COND: [(md03::Md03Cond, u8); 2] = [(md03::Md03Cond::Estimate, b'E'), (md03::Md03Cond::NoEstimate, b'N')];

fn xinit_of(p: &Problem) -> md03::Xinit {
    if p.ints[0] == 0 { md03::Xinit::Given } else { md03::Xinit::Random([p.ints[3], p.ints[4], p.ints[5], p.ints[6]]) }
}

fn md03bd_rust(p: &mut Problem) -> Status {
    let opt = md03::Md03bdOptions {
        itmax: md03bd_itmax(p) as usize,
        factor: p.scalars[0],
        nprint: 0,
        ftol: p.scalars[1],
        xtol: p.scalars[2],
        gtol: p.scalars[3],
        tol: p.scalars[4],
    };
    let (xinit, scale, cond) = (xinit_of(p), pick(&MD_SCALE, p.ints[1]).0, pick(&MD_COND, p.ints[2]).0);
    let [x, diag, e] = &mut p.mats[..] else { unreachable!() };
    let r = md03::md03bd(xinit, scale, cond, &mut Md03bdRef, MD03_M, opt, x.col_as_slice_mut(0), diag.col_as_slice_mut(0));
    if let Ok(res) = &r {
        e.col_as_slice_mut(0).copy_from_slice(&res.e);
        let mut out = vec![res.nfev as i32, res.njev as i32, res.iwarn, res.iter as i32];
        out.extend(res.ipvt.iter().map(|&v| v as i32));
        out.push(res.ranks.first().copied().unwrap_or(0) as i32);
        p.ints[7..].copy_from_slice(&out);
        p.scalars[5] = res.fnorm;
        p.scalars[6] = res.par;
    }
    Status::from_result(&r)
}

fn md03bd_fortran(p: &mut Problem) -> Status {
    let (xinit, scale, cond) = (XINIT[p.ints[0] as usize], pick(&MD_SCALE, p.ints[1]).1, pick(&MD_COND, p.ints[2]).1);
    let (mut m, mut n, mut itmax, mut nprint) = (MD03_M as i32, MD03_N as i32, md03bd_itmax(p), 0);
    let [mut factor, mut ftol, mut xtol, mut gtol, mut tol, ..] = p.scalars[..] else { unreachable!() };
    let mut ipar = [MD03_M as i32, 0, 0, 0, 0];
    let (mut lipar, mut ld1, mut ld2, mut nfev, mut njev, mut iwarn, mut info) = (5, 1, 1, 0, 0, 0, 0);
    let (mut dpar1, mut dpar2) = ([0.0], [0.0]);
    let mut iwork = vec![0i32; MD03_N + 1];
    let mut ldwork = 2000;
    let mut dwork = vec![0.0; ldwork as usize];
    for k in 0..4 {
        dwork[k] = p.ints[3 + k] as f64;
    }
    let [x, diag, e] = &mut p.mats[..] else { unreachable!() };
    unsafe {
        ffi::md03bd_(&xinit, &scale, &cond, ffi::md03bf_ as *const c_void, ffi::md03ba_ as *const c_void,
            ffi::md03bb_ as *const c_void, &mut m, &mut n, &mut itmax, &mut factor, &mut nprint,
            ipar.as_mut_ptr(), &mut lipar, dpar1.as_mut_ptr(), &mut ld1, dpar2.as_mut_ptr(), &mut ld2,
            x.as_ptr_mut(), diag.as_ptr_mut(), &mut nfev, &mut njev, &mut ftol, &mut xtol, &mut gtol, &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1);
    }
    if info == 0 {
        e.col_as_slice_mut(0).copy_from_slice(&dwork[4..4 + MD03_M]);
        let mut out = vec![nfev, njev, iwarn, dwork[2] as i32];
        out.extend_from_slice(&iwork);
        p.ints[7..].copy_from_slice(&out);
        p.scalars[5] = dwork[1];
        p.scalars[6] = dwork[3];
    }
    Status::from_info(info)
}

/// FACTOR <= 0 is rejected by both (Fortran INFO = -10).
fn md03bd_bad_factor() -> Problem {
    let mut p = md03bd_make(1, &mut rng(5));
    p.scalars[0] = 0.0;
    p
}

// ---- MD03AD: Levenberg-Marquardt with Cholesky / CG steps, on the same 15x3 problem ----
// FCN computes e, J (full, via MD03BF) and J'e; JPJ is NF01BV ('D') or NF01BX ('I') on both sides.
// ints = [xinit, alg, seed(4), | nfev, njev, iwarn, iter, itercg]; scalars = [tol, cgtol, | fnorm, par];
// mats = [x (3x1)]. alg: 0..4 = Direct(F/P x U/L), 4 = Iterative.

fn md03ad_make(_: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = vec![rng.random_range(0..2), rng.random_range(0..5)];
    ints.extend((0..4).map(|_| rng.random_range(0..4096)));
    ints.extend([0; 5]);
    let tolr = |rng: &mut SmallRng| if rng.random_bool(0.5) { -1.0 } else { 10f64.powi(rng.random_range(-8..-4)) };
    let scalars = vec![tolr(rng), tolr(rng), 0.0, 0.0];
    Problem { mats: vec![Mat::from_fn(MD03_N, 1, |_, _| rng.random_range(0.5..1.5))], scalars, ints }
}

/// J'e of the full m-by-n Jacobian (column stride `ldj`), the same loop on both sides.
fn jte_of(j: &[f64], ldj: usize, e: &[f64], jte: &mut [f64]) {
    for (k, t) in jte.iter_mut().enumerate() {
        *t = (0..e.len()).map(|i| j[i + k * ldj] * e[i]).sum();
    }
}

struct Md03adRef;

impl md03::Md03adProblem for Md03adRef {
    fn jac_shape(&self, m: usize, n: usize) -> (usize, usize) {
        (m, n)
    }
    fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Res<i32> {
        md03::md03bf(1, MD03_M, MD03_N, x, e, Mat::<f64>::zeros(0, 0).as_mut())?;
        Ok(0)
    }
    fn jac(&mut self, x: &[f64], e: &[f64], mut j: MatMut<'_, f64>, jte: &mut [f64]) -> Res<(i32, i64)> {
        md03::md03bf(2, MD03_M, MD03_N, x, &mut [], j.as_mut())?;
        let full: Vec<f64> = (0..MD03_N).flat_map(|k| (0..MD03_M).map(move |i| (i, k))).map(|(i, k)| j[(i, k)]).collect();
        jte_of(&full, MD03_M, e, jte);
        Ok((0, 0))
    }
}

/// Fortran-ABI FCN for MD03AD: MD03BF for e and J, plus J'e and the IFLAG = 3 sizes.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn md03ad_fcn(
    iflag: *mut i32, m: *mut i32, n: *mut i32, ipar: *mut i32, lipar: *mut i32, dpar1: *mut f64, ldpar1: *mut i32,
    dpar2: *mut f64, ldpar2: *mut i32, x: *mut f64, nfevl: *mut i32, e: *mut f64, j: *mut f64, ldj: *mut i32,
    jte: *mut f64, dwork: *mut f64, ldwork: *mut i32, info: *mut i32,
) {
    unsafe {
        *info = 0;
        match *iflag {
            1 | 2 => {
                ffi::md03bf_(iflag, m, n, ipar, lipar, dpar1, ldpar1, dpar2, ldpar2, x, nfevl, e, j, ldj, dwork, ldwork, info);
                if *iflag == 2 {
                    let (mm, nn, l) = (*m as usize, *n as usize, *ldj as usize);
                    let js = std::slice::from_raw_parts(j, l * nn);
                    let es = std::slice::from_raw_parts(e, mm);
                    jte_of(js, l, es, std::slice::from_raw_parts_mut(jte, nn));
                }
            }
            3 => {
                let (mm, nn) = (*m, *n);
                *ldj = mm;
                let s = std::slice::from_raw_parts_mut(ipar, 5);
                s.copy_from_slice(&[mm * nn, 0, 0, mm, mm]);
            }
            _ => {}
        }
    }
}

fn md03ad_alg(i: i32) -> (md03::Md03adAlg, u8, u8, u8) {
    use md03::Md03adAlg::{Direct, Iterative};
    match i {
        0 => (Direct(Stor::Full, Uplo::Upper), b'D', b'F', b'U'),
        1 => (Direct(Stor::Full, Uplo::Lower), b'D', b'F', b'L'),
        2 => (Direct(Stor::Packed, Uplo::Upper), b'D', b'P', b'U'),
        3 => (Direct(Stor::Packed, Uplo::Lower), b'D', b'P', b'L'),
        _ => (Iterative, b'I', b'F', b'U'),
    }
}

fn md03ad_rust(p: &mut Problem) -> Status {
    let opt = md03::Md03adOptions { itmax: 100, nprint: 0, tol: p.scalars[0], cgtol: p.scalars[1] };
    let xinit = if p.ints[0] == 0 { md03::Xinit::Given } else { md03::Xinit::Random([p.ints[2], p.ints[3], p.ints[4], p.ints[5]]) };
    let alg = md03ad_alg(p.ints[1]).0;
    let m = p.mats.get(1).map_or(MD03_M, |e| e.nrows());
    let r = md03::md03ad(xinit, alg, &mut Md03adRef, m, opt, p.mats[0].col_as_slice_mut(0));
    if let Ok(res) = &r {
        p.ints[6..].copy_from_slice(&[res.nfev as i32, res.njev as i32, res.iwarn, res.iter as i32, res.itercg as i32]);
        p.scalars[2] = res.fnorm;
        p.scalars[3] = res.par;
    }
    Status::from_result(&r)
}

/// Purpose: Drop the MD03AD iteration and evaluation counts (NFEV, NJEV, ITER, ITERCG) before comparing,
/// and the solution and its outputs when IWARN = 2.
/// Rationale: Rounding differences (faer and the la kernels against reference BLAS) let the Levenberg-Marquardt
/// path take a different number of steps; n=1 seed 11 differed before the SIMD work too (35 against 34). With IWARN = 2 the inner conjugate-gradient solve stopped unconverged, and the iterate
/// then depends on rounding: n=1 seed 11 ended 1e6 apart (33 against 35 iterations). IWARN itself, and
/// the solution of every run without that warning, are still compared.
/// Reference: plans/20261218_173616_complete-slicot-port.md
/// Reference: plans/20261219_202851_debug-md03ad-mb03vd-mb04xd-tg01id-ab09cx.md
fn md03ad_clean(p: &mut Problem) {
    for k in [6, 7, 9, 10] {
        p.ints[k] = 0;
    }
    if p.ints[8] == 2 {
        p.mats[0].fill(0.0);
        p.scalars[2..].fill(0.0);
    }
}

fn md03ad_fortran(p: &mut Problem) -> Status {
    let (_, alg, stor, uplo) = md03ad_alg(p.ints[1]);
    let xinit = XINIT[p.ints[0] as usize];
    let jpj = if alg == b'D' { ffi::nf01bv_ as *const c_void } else { ffi::nf01bx_ as *const c_void };
    let m = p.mats.get(1).map_or(MD03_M, |e| e.nrows());
    let (mut m, mut n, mut itmax, mut nprint) = (m as i32, MD03_N as i32, 100, 0);
    let mut ipar = [MD03_M as i32, 0, 0, 0, 0];
    let (mut lipar, mut ld1, mut ld2, mut nfev, mut njev, mut iwarn, mut info) = (5, 1, 1, 0, 0, 0, 0);
    let (mut dpar1, mut dpar2) = ([0.0], [0.0]);
    let (mut tol, mut cgtol) = (p.scalars[0], p.scalars[1]);
    let mut ldwork = 2000;
    let mut dwork = vec![0.0; ldwork as usize];
    for k in 0..4 {
        dwork[k] = p.ints[2 + k] as f64;
    }
    let x = &mut p.mats[0];
    unsafe {
        ffi::md03ad_(&xinit, &alg, &stor, &uplo, md03ad_fcn as *const c_void, jpj, &mut m, &mut n, &mut itmax, &mut nprint,
            ipar.as_mut_ptr(), &mut lipar, dpar1.as_mut_ptr(), &mut ld1, dpar2.as_mut_ptr(), &mut ld2, x.as_ptr_mut(),
            &mut nfev, &mut njev, &mut tol, &mut cgtol, dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1, 1);
    }
    if info == 0 {
        p.ints[6..].copy_from_slice(&[nfev, njev, iwarn, dwork[2] as i32, dwork[3] as i32]);
        p.scalars[2] = dwork[1];
        p.scalars[3] = dwork[4];
    }
    Status::from_info(info)
}

/// N = 3 > M = 2 is rejected by both (Fortran INFO = -8). mats[1] only carries M.
fn md03ad_bad_n() -> Problem {
    let mut p = md03ad_make(1, &mut rng(9));
    p.mats.push(Mat::zeros(2, 1));
    p
}

/// A random start (XINIT = 'R', entries in (-1, 1)) may lie near a pole of the MD03BF
/// model, where the iteration is chaotic and rounding differences between the two QR
/// implementations grow without bound; only a few iterations are compared from there.
fn md03bd_itmax(p: &Problem) -> i32 {
    if p.ints[0] == 1 { 3 } else { 100 }
}
