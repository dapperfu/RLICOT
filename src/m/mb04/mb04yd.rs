//! MB04YD: partial diagonalization of a bidiagonal matrix, separating the
//! singular values below a bound (SSS-MB04YD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{EPS, PRECISION, SAFE_MIN};
use crate::la::dlasv2::dlasv2;
use crate::m::mb02::mb02ny;
use crate::m::mb03::{mb03md, mb03nd};
use crate::m::mb04::{mb04yw, JobQz};
use faer::MatMut;

/// Output of [`mb04yd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mb04yd {
    /// Number of singular values of the bidiagonal matrix greater than `theta`.
    pub rank: usize,
    /// The bound (computed by MB03MD when a rank was given; else the input).
    pub theta: f64,
    /// 1 when the requested rank was lowered because of coinciding singular values.
    pub iwarn: i32,
}

/// `Some(m)` when the transformation matrix is referenced.
fn opt<'a>(on: bool, m: &'a mut MatMut<'_, f64>) -> Option<MatMut<'a, f64>> {
    if on {
        Some(m.as_mut())
    } else {
        None
    }
}

/// DROT on columns `c1`, `c2` (1-based).
fn rot_cols(a: &mut MatMut<'_, f64>, c1: usize, c2: usize, c: f64, s: f64) {
    // Reference: plans/20261219_184953_simd-vectorization.md
    let (c1, c2) = a.as_mut().two_cols_mut(c1 - 1, c2 - 1);
    crate::la::simd::with_col_mut(c1, |xs| {
        crate::la::simd::with_col_mut(c2, |ys| {
            for (xi, yi) in xs.iter_mut().zip(ys.iter_mut()) {
                let (x, y) = (*xi, *yi);
                *xi = c * x + s * y;
                *yi = c * y - s * x;
            }
        });
    });
}

/// MB04YD: reduce the p x p upper bidiagonal `J` (diagonal `q`, superdiagonal
/// `e`, p = min(m, n)) by QR/QL sweeps until it splits into blocks whose
/// singular values are all `> theta` or all `<= theta`; `inul[i]` marks
/// the diagonal entries that belong to singular values `<= theta`.
/// With `rank = Some(r)`, `theta` is first computed (MB03MD) so that `J` has
/// p - r singular values `<= theta`; with `None`, the given `theta >= 0` is used.
/// Left rotations update `u` (m x p) and right rotations `v` (n x p) as
/// `jobu`, `jobv` say.
///
/// Purpose: Core of the total least squares solvers (MB02ND).
/// Rationale: Faithful port of the iteration so that `u`, `v` match the Fortran.
/// Constraints: Error `Computation(1)` when 30*p QR/QL sweeps do not converge
/// (`q`, `e` are rescaled back first, as in the Fortran).
/// Reference: Req: SSS-MB04YD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb04yd(
    jobu: JobQz,
    jobv: JobQz,
    m: usize,
    n: usize,
    rank: Option<usize>,
    theta: f64,
    q: &mut [f64],
    e: &mut [f64],
    mut u: MatMut<'_, f64>,
    mut v: MatMut<'_, f64>,
    inul: &mut [bool],
    tol: f64,
    reltol: f64,
) -> Result<Mb04yd> {
    let p = m.min(n);
    let ljobua = jobu != JobQz::None;
    let ljobva = jobv != JobQz::None;
    if rank.is_some_and(|r| r > p) {
        return Err(Error::IllegalArgument("RANK"));
    }
    if rank.is_none() && theta < 0.0 {
        return Err(Error::IllegalArgument("THETA"));
    }
    if q.len() < p || e.len() + 1 < p || inul.len() < p {
        return Err(Error::IllegalArgument("Q, E or INUL"));
    }
    if ljobua && (u.nrows() != m || u.ncols() < p) {
        return Err(Error::IllegalArgument("U"));
    }
    if ljobva && (v.nrows() != n || v.ncols() < p) {
        return Err(Error::IllegalArgument("V"));
    }
    let mut out = Mb04yd { rank: rank.unwrap_or(0), theta, iwarn: 0 };
    if p == 0 {
        if rank.is_some() {
            out.theta = 0.0;
        }
        out.rank = 0;
        return Ok(out);
    }
    let q = &mut q[..p];
    let e = &mut e[..p - 1];
    let mut tolabs = tol;
    let mut tolrel = reltol;
    let mut smax = q[p - 1].abs();
    for j in 0..p - 1 {
        smax = smax.max(q[j].abs()).max(e[j].abs());
    }
    let safemn = SAFE_MIN;
    let eps = EPS;
    if tolabs <= 0.0 {
        tolabs = eps * smax;
    }
    let x = PRECISION;
    if tolrel <= x {
        tolrel = x;
    }
    let thresh = 10f64.max(100f64.min(eps.powf(-0.125))) * eps;
    let smlnum = safemn / eps;
    let rmin = smlnum.sqrt();
    let rmax = (1.0 / rmin).min(1.0 / safemn.sqrt().sqrt());
    let mut thetac = theta;
    let mut sigma = 1.0;
    let iascl = if smax > 0.0 && smax < rmin {
        sigma = rmin / smax;
        true
    } else if smax > rmax {
        sigma = rmax / smax;
        true
    } else {
        false
    };
    if iascl {
        q.iter_mut().for_each(|x| *x *= sigma);
        e.iter_mut().for_each(|x| *x *= sigma);
        thetac = sigma * theta;
        tolabs *= sigma;
    }
    let mut q2 = vec![0.0; p];
    let mut e2 = vec![0.0; p - 1];
    let mut pivmin = q[p - 1].powi(2);
    q2[p - 1] = pivmin;
    for j in 0..p - 1 {
        q2[j] = q[j].powi(2);
        e2[j] = e[j].powi(2);
        pivmin = pivmin.max(q2[j]).max(e2[j]);
    }
    pivmin = (pivmin * safemn).max(safemn);
    if jobu == JobQz::Init {
        u.fill(0.0);
        for i in 0..p.min(m) {
            u[(i, i)] = 1.0;
        }
    }
    if jobv == JobQz::Init {
        v.fill(0.0);
        for i in 0..p.min(n) {
            v[(i, i)] = 1.0;
        }
    }
    let r = if let Some(rk) = rank {
        let res = mb03md(p - rk, thetac, q, e, &q2, &e2, pivmin, tolabs, tolrel)?;
        thetac = res.theta;
        out.iwarn = res.iwarn;
        out.theta = if iascl { thetac / sigma } else { thetac };
        if res.l == 0 {
            return Ok(out);
        }
        p - res.l
    } else {
        p - mb03nd(thetac, &q2, &e2, pivmin)?
    };
    let mut rk = p - inul[..p].iter().filter(|&&b| b).count();
    // 1-based indices below, as in the Fortran.
    let mut k = p;
    let (mut oldi, mut oldk) = (usize::MAX, usize::MAX);
    let mut iter = 0;
    let maxit = 30 * p;
    let mut qrit = false;
    let mut info = 0;
    while rk > r && k > 0 {
        while k > 0 && inul[k - 1] {
            k -= 1;
        }
        if k == 0 {
            out.rank = rk;
            return Ok(out);
        }
        let mut noc12 = true;
        let (mut i, mut x, mut j, mut numeig) = (k, 0.0, 0, 0);
        while iter < maxit && noc12 {
            i = k;
            x = q[i - 1].abs();
            let mut shift = x;
            while i > 1 && x > tolabs && e[i - 2].abs() > tolabs {
                i -= 1;
                x = q[i - 1].abs();
                if x < shift {
                    shift = x;
                }
            }
            j = k - i + 1;
            if x <= tolabs || k == i {
                noc12 = false;
            } else {
                numeig = mb03nd(thetac, &q2[i - 1..i - 1 + j], &e2[i - 1..], pivmin)?;
                if numeig >= j || numeig == 0 {
                    noc12 = false;
                }
            }
            if noc12 {
                if j == 2 {
                    let s = dlasv2(q[i - 1], e[i - 1], q[k - 1]);
                    q[i - 1] = s.ssmax;
                    q[k - 1] = s.ssmin;
                    e[i - 1] = 0.0;
                    rk -= 1;
                    inul[k - 1] = true;
                    noc12 = false;
                    if ljobua {
                        rot_cols(&mut u, i, k, s.csl, s.snl);
                    }
                    if ljobva {
                        rot_cols(&mut v, i, k, s.csr, s.snr);
                    }
                } else {
                    if i != oldi || k != oldk {
                        qrit = q[i - 1].abs() >= q[k - 1].abs();
                    }
                    oldi = i;
                    if qrit {
                        if e[k - 2].abs() <= thresh * q[k - 1].abs() {
                            e[k - 2] = 0.0;
                        }
                    } else if e[i - 1].abs() <= thresh * q[i - 1].abs() {
                        e[i - 1] = 0.0;
                    }
                    mb04yw(qrit, ljobua, ljobva, m, n, i - 1, k - 1, shift, q, e, u.as_mut(), v.as_mut())?;
                    if qrit {
                        if e[k - 2].abs() <= tolabs {
                            e[k - 2] = 0.0;
                        }
                    } else if e[i - 1].abs() <= tolabs {
                        e[i - 1] = 0.0;
                    }
                    q2[k - 1] = q[k - 1].powi(2);
                    for i1 in i..k {
                        q2[i1 - 1] = q[i1 - 1].powi(2);
                        e2[i1 - 1] = e[i1 - 1].powi(2);
                    }
                    iter += 1;
                }
            }
        }
        if iter >= maxit {
            info = 1;
            break;
        }
        if x <= tolabs {
            mb02ny(i - 1, k - 1, q, e, opt(ljobua, &mut u), opt(ljobva, &mut v))?;
            inul[i - 1] = true;
            rk -= 1;
        } else {
            if j >= 2 {
                if numeig == j {
                    for i1 in i..=k {
                        inul[i1 - 1] = true;
                    }
                    rk -= j;
                    k -= j;
                } else {
                    k = i - 1;
                }
            } else {
                if x <= thetac + tolabs {
                    inul[i - 1] = true;
                    rk -= 1;
                }
                k -= 1;
            }
            oldk = k;
        }
    }
    if iascl {
        q.iter_mut().for_each(|x| *x /= sigma);
        e.iter_mut().for_each(|x| *x /= sigma);
    }
    out.rank = rk;
    if info == 1 {
        return Err(Error::Computation { info: 1, reason: "QR/QL iteration did not converge" });
    }
    Ok(out)
}
