//! SB04PX: solve `op(TL)*X*op(TR) + ISGN*X = SCALE*B` for 1x1 or 2x2 blocks (SSS-SB04PX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use faer::{MatMut, MatRef};

/// Outputs of [`sb04px`] besides `X`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb04pxResult {
    /// Scale factor `<= 1` chosen to prevent overflow of `X`.
    pub scale: f64,
    /// Infinity norm of `X`.
    pub xnorm: f64,
    /// Fortran INFO = 1: `TL` and `-ISGN*TR` have almost reciprocal
    /// eigenvalues, so the equation was perturbed to make it nonsingular.
    pub perturbed: bool,
}

/// SB04PX: solve for the `n1 x n2` matrix `X` (`n1, n2 <= 2`) in
/// `op(TL)*X*op(TR) + isgn*X = scale*B`, where `op(T) = T'` when the
/// corresponding `tranl`/`tranr` flag is set. `tl` is `n1 x n1`, `tr` is
/// `n2 x n2`, `b` and `x` are `n1 x n2`. Gaussian elimination with complete
/// pivoting is used, as in the Fortran routine.
pub fn sb04px(
    tranl: bool,
    tranr: bool,
    isgn: i32,
    tl: MatRef<'_, f64>,
    tr: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut x: MatMut<'_, f64>,
) -> Result<Sb04pxResult> {
    let n1 = tl.nrows();
    let n2 = tr.nrows();
    if isgn != 1 && isgn != -1 {
        return Err(Error::IllegalArgument("ISGN"));
    }
    if n1 > 2 || tl.ncols() != n1 {
        return Err(Error::IllegalArgument("TL"));
    }
    if n2 > 2 || tr.ncols() != n2 {
        return Err(Error::IllegalArgument("TR"));
    }
    if b.nrows() != n1 || b.ncols() != n2 {
        return Err(Error::IllegalArgument("B"));
    }
    if x.nrows() != n1 || x.ncols() != n2 {
        return Err(Error::IllegalArgument("X"));
    }
    let mut res = Sb04pxResult { scale: 1.0, xnorm: 0.0, perturbed: false };
    if n1 == 0 || n2 == 0 {
        return Ok(res);
    }
    let eps = PRECISION;
    let smlnum = SAFE_MIN / eps;
    let sgn = isgn as f64;
    let l = |i: usize, j: usize| tl[(i - 1, j - 1)];
    let r = |i: usize, j: usize| tr[(i - 1, j - 1)];

    if n1 == 1 && n2 == 1 {
        let mut tau1 = l(1, 1) * r(1, 1) + sgn;
        let mut bet = tau1.abs();
        if bet <= smlnum {
            tau1 = smlnum;
            bet = smlnum;
            res.perturbed = true;
        }
        let gam = b[(0, 0)].abs();
        if smlnum * gam > bet {
            res.scale = 1.0 / gam;
        }
        x[(0, 0)] = (b[(0, 0)] * res.scale) / tau1;
        res.xnorm = x[(0, 0)].abs();
        return Ok(res);
    }

    if n1 + n2 == 3 {
        // 1x2 or 2x1: a 2x2 system solved with complete pivoting.
        let smin;
        let mut tmp;
        let mut btmp;
        if n1 == 1 {
            smin = (r(1, 1).abs().max(r(1, 2).abs()).max(r(2, 1).abs()).max(r(2, 2).abs()) * l(1, 1).abs() * eps)
                .max(smlnum);
            tmp = [l(1, 1) * r(1, 1) + sgn, 0.0, 0.0, l(1, 1) * r(2, 2) + sgn];
            if tranr {
                tmp[1] = l(1, 1) * r(2, 1);
                tmp[2] = l(1, 1) * r(1, 2);
            } else {
                tmp[1] = l(1, 1) * r(1, 2);
                tmp[2] = l(1, 1) * r(2, 1);
            }
            btmp = [b[(0, 0)], b[(0, 1)]];
        } else {
            smin = (l(1, 1).abs().max(l(1, 2).abs()).max(l(2, 1).abs()).max(l(2, 2).abs()) * r(1, 1).abs() * eps)
                .max(smlnum);
            tmp = [l(1, 1) * r(1, 1) + sgn, 0.0, 0.0, l(2, 2) * r(1, 1) + sgn];
            if tranl {
                tmp[1] = l(1, 2) * r(1, 1);
                tmp[2] = l(2, 1) * r(1, 1);
            } else {
                tmp[1] = l(2, 1) * r(1, 1);
                tmp[2] = l(1, 2) * r(1, 1);
            }
            btmp = [b[(0, 0)], b[(1, 0)]];
        }
        const LOCU12: [usize; 4] = [2, 3, 0, 1];
        const LOCL21: [usize; 4] = [1, 0, 3, 2];
        const LOCU22: [usize; 4] = [3, 2, 1, 0];
        const XSWPIV: [bool; 4] = [false, false, true, true];
        const BSWPIV: [bool; 4] = [false, true, false, true];
        let ipiv = idamax(&tmp);
        let mut u11 = tmp[ipiv];
        if u11.abs() <= smin {
            res.perturbed = true;
            u11 = smin;
        }
        let u12 = tmp[LOCU12[ipiv]];
        let l21 = tmp[LOCL21[ipiv]] / u11;
        let mut u22 = tmp[LOCU22[ipiv]] - u12 * l21;
        if u22.abs() <= smin {
            res.perturbed = true;
            u22 = smin;
        }
        if BSWPIV[ipiv] {
            let t = btmp[1];
            btmp[1] = btmp[0] - l21 * t;
            btmp[0] = t;
        } else {
            btmp[1] -= l21 * btmp[0];
        }
        if (2.0 * smlnum) * btmp[1].abs() > u22.abs() || (2.0 * smlnum) * btmp[0].abs() > u11.abs() {
            res.scale = 0.5 / btmp[0].abs().max(btmp[1].abs());
            btmp[0] *= res.scale;
            btmp[1] *= res.scale;
        }
        let mut x2 = [0.0, btmp[1] / u22];
        x2[0] = btmp[0] / u11 - (u12 / u11) * x2[1];
        if XSWPIV[ipiv] {
            x2.swap(0, 1);
        }
        x[(0, 0)] = x2[0];
        if n1 == 1 {
            x[(0, 1)] = x2[1];
            res.xnorm = x2[0].abs() + x2[1].abs();
        } else {
            x[(1, 0)] = x2[1];
            res.xnorm = x2[0].abs().max(x2[1].abs());
        }
        return Ok(res);
    }

    // 2x2: a 4x4 system solved with complete pivoting.
    let mut smin = r(1, 1).abs().max(r(1, 2).abs()).max(r(2, 1).abs()).max(r(2, 2).abs());
    smin *= l(1, 1).abs().max(l(1, 2).abs()).max(l(2, 1).abs()).max(l(2, 2).abs());
    smin = (eps * smin).max(smlnum);
    let mut t = [[0.0f64; 4]; 4];
    t[0][0] = l(1, 1) * r(1, 1) + sgn;
    t[1][1] = l(2, 2) * r(1, 1) + sgn;
    t[2][2] = l(1, 1) * r(2, 2) + sgn;
    t[3][3] = l(2, 2) * r(2, 2) + sgn;
    // (lp, lq) = entries of op(TL) at (1,2) and (2,1); likewise (rp, rq) of op(TR)'s (2,1), (1,2).
    let (lp, lq) = if tranl { (l(2, 1), l(1, 2)) } else { (l(1, 2), l(2, 1)) };
    t[0][1] = lp * r(1, 1);
    t[1][0] = lq * r(1, 1);
    t[2][3] = lp * r(2, 2);
    t[3][2] = lq * r(2, 2);
    let (rp, rq) = if tranr { (r(1, 2), r(2, 1)) } else { (r(2, 1), r(1, 2)) };
    t[0][2] = l(1, 1) * rp;
    t[1][3] = l(2, 2) * rp;
    t[2][0] = l(1, 1) * rq;
    t[3][1] = l(2, 2) * rq;
    t[0][3] = lp * rp;
    t[1][2] = lq * rp;
    t[2][1] = lp * rq;
    t[3][0] = lq * rq;
    let mut btmp = [b[(0, 0)], b[(1, 0)], b[(0, 1)], b[(1, 1)]];
    let mut jpiv = [0usize; 4];
    for i in 0..3 {
        let mut xmax = 0.0;
        let (mut ipsv, mut jpsv) = (i, i);
        for ip in i..4 {
            for jp in i..4 {
                if t[ip][jp].abs() >= xmax {
                    xmax = t[ip][jp].abs();
                    ipsv = ip;
                    jpsv = jp;
                }
            }
        }
        if ipsv != i {
            t.swap(ipsv, i);
            btmp.swap(i, ipsv);
        }
        if jpsv != i {
            for row in t.iter_mut() {
                row.swap(jpsv, i);
            }
        }
        jpiv[i] = jpsv;
        if t[i][i].abs() < smin {
            res.perturbed = true;
            t[i][i] = smin;
        }
        for j in i + 1..4 {
            t[j][i] /= t[i][i];
            btmp[j] -= t[j][i] * btmp[i];
            for k in i + 1..4 {
                t[j][k] -= t[j][i] * t[i][k];
            }
        }
    }
    if t[3][3].abs() < smin {
        t[3][3] = smin;
    }
    if (0..4).any(|k| (8.0 * smlnum) * btmp[k].abs() > t[k][k].abs()) {
        res.scale = 0.125 / btmp.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        btmp.iter_mut().for_each(|v| *v *= res.scale);
    }
    let mut tmp = [0.0f64; 4];
    for k in (0..4).rev() {
        let temp = 1.0 / t[k][k];
        tmp[k] = btmp[k] * temp;
        for j in k + 1..4 {
            tmp[k] -= (temp * t[k][j]) * tmp[j];
        }
    }
    for i in (0..3).rev() {
        if jpiv[i] != i {
            tmp.swap(i, jpiv[i]);
        }
    }
    x[(0, 0)] = tmp[0];
    x[(1, 0)] = tmp[1];
    x[(0, 1)] = tmp[2];
    x[(1, 1)] = tmp[3];
    res.xnorm = (tmp[0].abs() + tmp[2].abs()).max(tmp[1].abs() + tmp[3].abs());
    Ok(res)
}

/// IDAMAX: index of the first entry of largest magnitude.
fn idamax(v: &[f64]) -> usize {
    let mut k = 0;
    for i in 1..v.len() {
        if v[i].abs() > v[k].abs() {
            k = i;
        }
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn residual(tranl: bool, tranr: bool, isgn: i32, tl: &Mat<f64>, tr: &Mat<f64>, b: &Mat<f64>) -> f64 {
        let mut x = Mat::<f64>::zeros(b.nrows(), b.ncols());
        let res = sb04px(tranl, tranr, isgn, tl.as_ref(), tr.as_ref(), b.as_ref(), x.as_mut()).unwrap();
        assert_eq!(res.scale, 1.0);
        assert!(!res.perturbed);
        let opl = if tranl { tl.transpose().to_owned() } else { tl.clone() };
        let opr = if tranr { tr.transpose().to_owned() } else { tr.clone() };
        let lhs = &opl * &x * &opr + &x * faer::Scale(isgn as f64);
        let mut xn = 0.0f64;
        for i in 0..x.nrows() {
            xn = xn.max((0..x.ncols()).map(|j| x[(i, j)].abs()).sum());
        }
        assert!((xn - res.xnorm).abs() < 1e-14 * xn);
        (lhs - b).norm_max()
    }

    #[test]
    fn all_block_sizes() {
        let l2 = mat![[1.0, 2.0], [-3.0, 0.5]];
        let r2 = mat![[0.7, -1.2], [0.4, 2.0]];
        let l1 = mat![[1.5]];
        let r1 = mat![[-0.25]];
        for &(tl_, tr_) in &[(false, false), (true, false), (false, true), (true, true)] {
            for isgn in [1, -1] {
                assert!(residual(tl_, tr_, isgn, &l1, &r1, &mat![[2.0]]) < 1e-14);
                assert!(residual(tl_, tr_, isgn, &l1, &r2, &mat![[2.0, -1.0]]) < 1e-14);
                assert!(residual(tl_, tr_, isgn, &l2, &r1, &mat![[2.0], [-1.0]]) < 1e-14);
                assert!(residual(tl_, tr_, isgn, &l2, &r2, &mat![[2.0, -1.0], [0.5, 3.0]]) < 1e-13);
            }
        }
    }

    #[test]
    fn singular_and_args() {
        // TL*TR + ISGN = 0: the equation is perturbed.
        let one = mat![[1.0]];
        let mut x = Mat::<f64>::zeros(1, 1);
        let r = sb04px(false, false, -1, one.as_ref(), one.as_ref(), one.as_ref(), x.as_mut()).unwrap();
        assert!(r.perturbed);
        let e = sb04px(false, false, 2, one.as_ref(), one.as_ref(), one.as_ref(), x.as_mut());
        assert_eq!(e, Err(Error::IllegalArgument("ISGN")));
        let z = Mat::<f64>::zeros(0, 0);
        let b0 = Mat::<f64>::zeros(0, 1);
        let mut x0 = Mat::<f64>::zeros(0, 1);
        let r = sb04px(false, false, 1, z.as_ref(), one.as_ref(), b0.as_ref(), x0.as_mut()).unwrap();
        assert_eq!(r.xnorm, 0.0);
    }
}
