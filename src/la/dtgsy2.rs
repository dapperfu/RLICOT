//! DTGSY2 / DTGSYL (unblocked path) for both TRANS values and IJOB = 0..4,
//! with the DGETC2, DGESC2 and DLATDF kernels they use (LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::types::Trans;
use faer::{MatMut, MatRef};

const LDZ: usize = 8;
type Z = [[f64; LDZ]; LDZ];

/// DGETC2: LU factorization with complete pivoting of the leading `n x n`
/// part of `z`. Returns INFO (> 0 when a pivot was perturbed to SMIN).
fn dgetc2(n: usize, z: &mut Z, ipiv: &mut [usize; LDZ], jpiv: &mut [usize; LDZ]) -> usize {
    let eps = dlamch(Mach::Precision);
    let smlnum = dlamch(Mach::SafeMin) / eps;
    let mut info = 0;
    if n == 1 {
        ipiv[0] = 0;
        jpiv[0] = 0;
        if z[0][0].abs() < smlnum {
            info = 1;
            z[0][0] = smlnum;
        }
        return info;
    }
    let mut smin = 0.0;
    for i in 0..n - 1 {
        let mut xmax = 0.0;
        let (mut ipv, mut jpv) = (i, i);
        for ip in i..n {
            for jp in i..n {
                if z[ip][jp].abs() >= xmax {
                    xmax = z[ip][jp].abs();
                    ipv = ip;
                    jpv = jp;
                }
            }
        }
        if i == 0 {
            smin = (eps * xmax).max(smlnum);
        }
        if ipv != i {
            z.swap(ipv, i);
        }
        ipiv[i] = ipv;
        if jpv != i {
            for row in z.iter_mut().take(n) {
                row.swap(jpv, i);
            }
        }
        jpiv[i] = jpv;
        if z[i][i].abs() < smin {
            info = i + 1;
            z[i][i] = smin;
        }
        for j in i + 1..n {
            z[j][i] /= z[i][i];
        }
        for j in i + 1..n {
            for k in i + 1..n {
                z[j][k] -= z[j][i] * z[i][k];
            }
        }
    }
    if z[n - 1][n - 1].abs() < smin {
        info = n;
        z[n - 1][n - 1] = smin;
    }
    ipiv[n - 1] = n - 1;
    jpiv[n - 1] = n - 1;
    info
}

/// DLASWP on a vector: forward (`fwd`) or reverse application of `piv[0..n-1]`.
fn laswp(n: usize, x: &mut [f64], piv: &[usize; LDZ], fwd: bool) {
    let order: Vec<usize> = if fwd { (0..n - 1).collect() } else { (0..n - 1).rev().collect() };
    for k in order {
        x.swap(k, piv[k]);
    }
}

/// DGESC2: solve with the DGETC2 factors; returns the scale factor.
fn dgesc2(n: usize, z: &Z, rhs: &mut [f64], ipiv: &[usize; LDZ], jpiv: &[usize; LDZ]) -> f64 {
    let eps = dlamch(Mach::Precision);
    let smlnum = dlamch(Mach::SafeMin) / eps;
    laswp(n, rhs, ipiv, true);
    for i in 0..n - 1 {
        for j in i + 1..n {
            rhs[j] -= z[j][i] * rhs[i];
        }
    }
    let mut scale = 1.0;
    let mut imax = 0;
    for i in 1..n {
        if rhs[i].abs() > rhs[imax].abs() {
            imax = i;
        }
    }
    if 2.0 * smlnum * rhs[imax].abs() > z[n - 1][n - 1].abs() {
        let temp = 0.5 / rhs[imax].abs();
        rhs[..n].iter_mut().for_each(|v| *v *= temp);
        scale *= temp;
    }
    for i in (0..n).rev() {
        let temp = 1.0 / z[i][i];
        rhs[i] *= temp;
        for j in i + 1..n {
            rhs[i] -= rhs[j] * (z[i][j] * temp);
        }
    }
    laswp(n, rhs, jpiv, false);
    scale
}

/// DLASSQ: update `(scale, sumsq)` with the entries of `x` (classic algorithm).
fn dlassq(x: &[f64], scale: &mut f64, sumsq: &mut f64) {
    for &v in x {
        if v != 0.0 {
            let a = v.abs();
            if *scale < a {
                *sumsq = 1.0 + *sumsq * (*scale / a) * (*scale / a);
                *scale = a;
            } else {
                *sumsq += (a / *scale) * (a / *scale);
            }
        }
    }
}

/// DLACN2 returning the estimate and the final vector V (DGECON leaves V in
/// WORK(N+1:2N), which DLATDF uses as an approximate null vector).
fn dlacn2_v(n: usize, mut apply: impl FnMut(&mut [f64], bool)) -> (f64, Vec<f64>) {
    const ITMAX: usize = 5;
    let sgn = |t: f64| if t >= 0.0 { 1.0 } else { -1.0 };
    let asum = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
    let idamax = |x: &[f64]| {
        let mut j = 0;
        for i in 1..x.len() {
            if x[i].abs() > x[j].abs() {
                j = i;
            }
        }
        j
    };
    let mut x = vec![1.0 / n as f64; n];
    apply(&mut x, false);
    if n == 1 {
        return (x[0].abs(), x);
    }
    let mut v;
    let mut est = asum(&x);
    let mut isgn: Vec<f64> = x.iter().map(|&t| sgn(t)).collect();
    x.copy_from_slice(&isgn);
    apply(&mut x, true);
    let mut j = idamax(&x);
    let mut iter = 2;
    loop {
        x.iter_mut().for_each(|t| *t = 0.0);
        x[j] = 1.0;
        apply(&mut x, false);
        v = x.clone();
        let estold = est;
        est = asum(&v);
        let same = x.iter().zip(&isgn).all(|(&t, &s)| sgn(t) == s);
        if same || est <= estold {
            break;
        }
        for (t, s) in x.iter_mut().zip(isgn.iter_mut()) {
            *s = sgn(*t);
            *t = *s;
        }
        apply(&mut x, true);
        let jlast = j;
        j = idamax(&x);
        if x[jlast] != x[j].abs() && iter < ITMAX {
            iter += 1;
        } else {
            break;
        }
    }
    let mut alt = 1.0;
    for (i, t) in x.iter_mut().enumerate() {
        *t = alt * (1.0 + i as f64 / (n - 1) as f64);
        alt = -alt;
    }
    apply(&mut x, false);
    let temp = 2.0 * asum(&x) / (3 * n) as f64;
    if temp > est {
        v = x;
        est = temp;
    }
    (est, v)
}

/// DLATDF: contribution of one block system to the reciprocal Dif estimate.
fn dlatdf(
    ijob: usize,
    n: usize,
    z: &Z,
    rhs: &mut [f64],
    rdsum: &mut f64,
    rdscal: &mut f64,
    ipiv: &[usize; LDZ],
    jpiv: &[usize; LDZ],
) {
    let mut xp = [0.0; LDZ];
    if ijob != 2 {
        laswp(n, rhs, ipiv, true);
        let mut pmone = -1.0;
        for j in 0..n - 1 {
            let bp = rhs[j] + 1.0;
            let bm = rhs[j] - 1.0;
            let mut splus = 1.0;
            splus += (j + 1..n).map(|k| z[k][j] * z[k][j]).sum::<f64>();
            let sminu: f64 = (j + 1..n).map(|k| z[k][j] * rhs[k]).sum();
            splus *= rhs[j];
            if splus > sminu {
                rhs[j] = bp;
            } else if sminu > splus {
                rhs[j] = bm;
            } else {
                rhs[j] += pmone;
                pmone = 1.0;
            }
            let temp = -rhs[j];
            for k in j + 1..n {
                rhs[k] += temp * z[k][j];
            }
        }
        xp[..n - 1].copy_from_slice(&rhs[..n - 1]);
        xp[n - 1] = rhs[n - 1] + 1.0;
        rhs[n - 1] -= 1.0;
        let (mut splus, mut sminu) = (0.0, 0.0);
        for i in (0..n).rev() {
            let temp = 1.0 / z[i][i];
            xp[i] *= temp;
            rhs[i] *= temp;
            for k in i + 1..n {
                xp[i] -= xp[k] * (z[i][k] * temp);
                rhs[i] -= rhs[k] * (z[i][k] * temp);
            }
            splus += xp[i].abs();
            sminu += rhs[i].abs();
        }
        if splus > sminu {
            rhs[..n].copy_from_slice(&xp[..n]);
        }
        laswp(n, rhs, jpiv, false);
        dlassq(&rhs[..n], rdscal, rdsum);
    } else {
        // DGECON('I') on the LU factors: kase 1 applies inv(A)^T.
        let solve = |x: &mut [f64], tr: bool| {
            if !tr {
                for j in 0..n {
                    for i in j + 1..n {
                        x[i] -= x[j] * z[i][j];
                    }
                }
                for j in (0..n).rev() {
                    x[j] /= z[j][j];
                    for i in 0..j {
                        x[i] -= x[j] * z[i][j];
                    }
                }
            } else {
                for j in 0..n {
                    let s: f64 = (0..j).map(|i| z[i][j] * x[i]).sum();
                    x[j] = (x[j] - s) / z[j][j];
                }
                for j in (0..n).rev() {
                    let s: f64 = (j + 1..n).map(|i| z[i][j] * x[i]).sum();
                    x[j] -= s;
                }
            }
        };
        let (_, mut xm) = dlacn2_v(n, |x, t| solve(x, !t));
        laswp(n, &mut xm, ipiv, false);
        let temp = 1.0 / xm.iter().map(|v| v * v).sum::<f64>().sqrt();
        xm.iter_mut().for_each(|v| *v *= temp);
        for i in 0..n {
            xp[i] = xm[i] + rhs[i];
            rhs[i] -= xm[i];
        }
        dgesc2(n, z, rhs, ipiv, jpiv);
        dgesc2(n, z, &mut xp, ipiv, jpiv);
        let asum = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
        if asum(&xp[..n]) > asum(&rhs[..n]) {
            rhs[..n].copy_from_slice(&xp[..n]);
        }
        dlassq(&rhs[..n], rdscal, rdsum);
    }
}

/// Result of [`dtgsy2`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dtgsy2 {
    pub scale: f64,
    /// Number of block subsystems solved (PQ).
    pub pq: usize,
    /// LAPACK INFO > 0: some pivot was perturbed (common or close eigenvalues).
    pub info: usize,
}

/// Block starts of a quasi-triangular matrix, followed by `n`.
fn block_starts(t: MatRef<'_, f64>) -> Vec<usize> {
    let n = t.nrows();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        out.push(i);
        if i + 1 == n {
            break;
        }
        i += if t[(i + 1, i)] != 0.0 { 2 } else { 1 };
    }
    out.push(n);
    out
}

/// Purpose: DTGSY2 for TRANS = 'N' (`A R - L B = C`, `D R - L E = F`) or
/// TRANS = 'T' (`A' R + D' L = C`, `R B' + L E' = -F`), with `ijob` = 0
/// (solve) or 1/2 (Dif contribution through DLATDF, TRANS = 'N' only).
/// `(a, d)` and `(b, e)` are in generalized Schur form; the strictly lower
/// parts of `d` and `e` are taken as zero, as in the Fortran.
/// Rationale: each block system is built from the operator in the same
/// unknown/equation order as the explicit LAPACK Z matrices (the TRANS = 'T'
/// system is its transpose) and solved with DGETC2/DGESC2.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn dtgsy2(
    trans: Trans,
    ijob: usize,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatRef<'_, f64>,
    e: MatRef<'_, f64>,
    mut f: MatMut<'_, f64>,
    rdsum: &mut f64,
    rdscal: &mut f64,
) -> Dtgsy2 {
    let (m, n) = (a.nrows(), b.nrows());
    let notran = trans == Trans::No;
    let ia = block_starts(a);
    let ib = block_starts(b);
    let (p, q) = (ia.len() - 1, ib.len() - 1);
    let mut res = Dtgsy2 { scale: 1.0, pq: p * q, info: 0 };
    let dd = |i: usize, j: usize| if i > j { 0.0 } else { d[(i, j)] };
    let ee = |i: usize, j: usize| if i > j { 0.0 } else { e[(i, j)] };
    let mut solve_block = |is: usize, mb: usize, js: usize, nb: usize, c: &mut MatMut<'_, f64>, f: &mut MatMut<'_, f64>| {
        let k = mb * nb;
        let zdim = 2 * k;
        let mut zn: Z = [[0.0; LDZ]; LDZ];
        // Unknowns: vec(R) column-major, then vec(L); equations: C then F.
        for qq in 0..nb {
            for pp in 0..mb {
                let row = pp + qq * mb;
                for p2 in 0..mb {
                    zn[row][p2 + qq * mb] = a[(is + pp, is + p2)];
                    zn[k + row][p2 + qq * mb] = dd(is + pp, is + p2);
                }
                for q2 in 0..nb {
                    zn[row][k + pp + q2 * mb] = -b[(js + q2, js + qq)];
                    zn[k + row][k + pp + q2 * mb] = -ee(js + q2, js + qq);
                }
            }
        }
        let mut z: Z = [[0.0; LDZ]; LDZ];
        for i in 0..zdim {
            for j in 0..zdim {
                z[i][j] = if notran { zn[i][j] } else { zn[j][i] };
            }
        }
        let mut rhs = [0.0; LDZ];
        for qq in 0..nb {
            for pp in 0..mb {
                rhs[pp + qq * mb] = c[(is + pp, js + qq)];
                rhs[k + pp + qq * mb] = f[(is + pp, js + qq)];
            }
        }
        let (mut ipiv, mut jpiv) = ([0; LDZ], [0; LDZ]);
        let ierr = dgetc2(zdim, &mut z, &mut ipiv, &mut jpiv);
        if ierr > 0 {
            res.info = ierr;
        }
        if ijob == 0 || !notran {
            let scaloc = dgesc2(zdim, &z, &mut rhs, &ipiv, &jpiv);
            if scaloc != 1.0 {
                for jj in 0..n {
                    for ii in 0..m {
                        c[(ii, jj)] *= scaloc;
                        f[(ii, jj)] *= scaloc;
                    }
                }
                res.scale *= scaloc;
            }
        } else {
            dlatdf(ijob, zdim, &z, &mut rhs, rdsum, rdscal, &ipiv, &jpiv);
        }
        for qq in 0..nb {
            for pp in 0..mb {
                c[(is + pp, js + qq)] = rhs[pp + qq * mb];
                f[(is + pp, js + qq)] = rhs[k + pp + qq * mb];
            }
        }
        rhs
    };
    if notran {
        for jb in 0..q {
            let (js, je) = (ib[jb], ib[jb + 1]);
            let nb = je - js;
            for blk in (0..p).rev() {
                let (is, ie) = (ia[blk], ia[blk + 1]);
                let mb = ie - is;
                let k = mb * nb;
                let rhs = solve_block(is, mb, js, nb, &mut c, &mut f);
                if blk > 0 {
                    for qq in 0..nb {
                        for pp in 0..mb {
                            let r = rhs[pp + qq * mb];
                            for i in 0..is {
                                c[(i, js + qq)] -= a[(i, is + pp)] * r;
                                f[(i, js + qq)] -= d[(i, is + pp)] * r;
                            }
                        }
                    }
                }
                if jb + 1 < q {
                    for pp in 0..mb {
                        for qq in 0..nb {
                            let l = rhs[k + pp + qq * mb];
                            for j in je..n {
                                c[(is + pp, j)] += l * b[(js + qq, j)];
                                f[(is + pp, j)] += l * e[(js + qq, j)];
                            }
                        }
                    }
                }
            }
        }
    } else {
        for blk in 0..p {
            let (is, ie) = (ia[blk], ia[blk + 1]);
            let mb = ie - is;
            for jb in (0..q).rev() {
                let (js, je) = (ib[jb], ib[jb + 1]);
                let nb = je - js;
                let k = mb * nb;
                let rhs = solve_block(is, mb, js, nb, &mut c, &mut f);
                if jb > 0 {
                    for pp in 0..mb {
                        for qq in 0..nb {
                            let (r, l) = (rhs[pp + qq * mb], rhs[k + pp + qq * mb]);
                            for j in 0..js {
                                f[(is + pp, j)] += r * b[(j, js + qq)] + l * e[(j, js + qq)];
                            }
                        }
                    }
                }
                if blk + 1 < p {
                    for qq in 0..nb {
                        for pp in 0..mb {
                            let (r, l) = (rhs[pp + qq * mb], rhs[k + pp + qq * mb]);
                            for i in ie..m {
                                c[(i, js + qq)] -= a[(is + pp, i)] * r + d[(is + pp, i)] * l;
                            }
                        }
                    }
                }
            }
        }
    }
    res
}

/// Result of [`dtgsyl_job`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DtgsylJob {
    pub scale: f64,
    /// Dif estimate (set for TRANS = 'N' and IJOB >= 1; `None` otherwise).
    pub dif: Option<f64>,
    /// LAPACK INFO > 0 (perturbed pivots: common or close eigenvalues).
    pub info: usize,
}

/// Purpose: DTGSYL for any TRANS and IJOB = 0..4. ILAENV gives NB = 1 for
/// DTGSYL, so LAPACK always takes the unblocked DTGSY2 path ported here:
/// IJOB = 1/2 solve, then rerun on zero right-hand sides for Dif; IJOB = 3/4
/// only estimate Dif. Dimensions are checked by the caller.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn dtgsyl_job(
    trans: Trans,
    ijob: usize,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatRef<'_, f64>,
    e: MatRef<'_, f64>,
    mut f: MatMut<'_, f64>,
) -> Result<DtgsylJob> {
    let (m, n) = (a.nrows(), b.nrows());
    if ijob > 4 || (trans != Trans::No && ijob != 0) {
        return Err(Error::IllegalArgument("IJOB"));
    }
    let notran = trans == Trans::No;
    let mut out = DtgsylJob { scale: 1.0, dif: None, info: 0 };
    if m == 0 || n == 0 {
        if notran && ijob != 0 {
            out.dif = Some(0.0);
        }
        return Ok(out);
    }
    let mut isolve = 1;
    let mut ifunc = 0;
    if notran {
        if ijob >= 3 {
            ifunc = ijob - 2;
            c.fill(0.0);
            f.fill(0.0);
        } else if ijob >= 1 {
            isolve = 2;
        }
    }
    let mut saved = None;
    for iround in 1..=isolve {
        let (mut dsum, mut dscale) = (1.0, 0.0);
        let r = dtgsy2(trans, ifunc, a, b, c.as_mut(), d, e, f.as_mut(), &mut dsum, &mut dscale);
        out.scale = r.scale;
        if r.info > 0 {
            out.info = r.info;
        }
        if dscale != 0.0 {
            let num = if ijob == 1 || ijob == 3 { (2 * m * n) as f64 } else { r.pq as f64 };
            out.dif = Some(num.sqrt() / (dscale * dsum.sqrt()));
        }
        if isolve == 2 && iround == 1 {
            ifunc = ijob;
            saved = Some((out.scale, c.to_owned(), f.to_owned()));
            c.fill(0.0);
            f.fill(0.0);
        } else if isolve == 2 && iround == 2 {
            let (s, cs, fs) = saved.take().unwrap();
            c.copy_from(&cs);
            f.copy_from(&fs);
            out.scale = s;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn setup() -> (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>) {
        let a = mat![[1.0, 2.0, 0.5], [-1.0, 1.0, 0.3], [0.0, 0.0, 4.5]];
        let d = mat![[2.0, 0.0, 1.0], [0.0, 1.0, 0.4], [0.0, 0.0, 1.5]];
        let b = mat![[-2.0, 1.0], [0.0, 4.0]];
        let e = mat![[1.0, 0.5], [0.0, 2.0]];
        (a, b, d, e)
    }

    #[test]
    fn solves_both_transposes() {
        let (a, b, d, e) = setup();
        let r = Mat::from_fn(3, 2, |i, j| 1.0 + i as f64 - 0.5 * j as f64);
        let l = Mat::from_fn(3, 2, |i, j| 0.3 * i as f64 + j as f64);
        // TRANS = 'N': A R - L B = C, D R - L E = F.
        let mut c = &a * &r - &l * &b;
        let mut f = &d * &r - &l * &e;
        let o = dtgsyl_job(Trans::No, 1, a.as_ref(), b.as_ref(), c.as_mut(), d.as_ref(), e.as_ref(), f.as_mut()).unwrap();
        assert!(o.dif.unwrap() > 0.0);
        for i in 0..3 {
            for j in 0..2 {
                assert!((c[(i, j)] - r[(i, j)]).abs() < 1e-12 && (f[(i, j)] - l[(i, j)]).abs() < 1e-12);
            }
        }
        // TRANS = 'T': A' R + D' L = C, R B' + L E' = -F.
        let mut c = a.transpose() * &r + d.transpose() * &l;
        let mut f = -(&r * b.transpose() + &l * e.transpose());
        dtgsyl_job(Trans::Yes, 0, a.as_ref(), b.as_ref(), c.as_mut(), d.as_ref(), e.as_ref(), f.as_mut()).unwrap();
        for i in 0..3 {
            for j in 0..2 {
                assert!((c[(i, j)] - r[(i, j)]).abs() < 1e-12 && (f[(i, j)] - l[(i, j)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn dif_jobs() {
        let (a, b, d, e) = setup();
        for ijob in 1..=4 {
            let (mut c, mut f) = (Mat::<f64>::zeros(3, 2), Mat::<f64>::zeros(3, 2));
            let o = dtgsyl_job(Trans::No, ijob, a.as_ref(), b.as_ref(), c.as_mut(), d.as_ref(), e.as_ref(), f.as_mut()).unwrap();
            assert!(o.dif.unwrap().is_finite() && o.dif.unwrap() > 0.0, "{ijob}");
        }
    }
}
