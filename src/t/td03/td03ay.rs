//! TD03AY: observable companion realization of rows over common denominators (SSS-TD03AY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{Mat, MatRef};

/// State-space realization (A, B, C, D) returned by [`td03ay`].
#[derive(Debug, Clone)]
pub struct Td03ayOut {
    pub a: Mat<f64>,
    pub b: Mat<f64>,
    pub c: Mat<f64>,
    pub d: Mat<f64>,
}

/// TD03AY: state-space realization in observable companion form of
/// T(s) = inv(D(s))*U(s), D(s) diagonal with row i of degree `index[i]`.
///
/// `dcoeff` is pwork-by-(max index + 1), row i holding the coefficients of
/// D_i(s) in decreasing powers; `ucoeff[k]` is the pwork-by-mwork coefficient
/// of s**(degree-k) of U(s). The order is N = sum(index). Fails with
/// INFO = i when the leading coefficient of row i is too small (overflow).
///
/// Purpose: Realization step used by TD03AD.
/// Rationale: Ported faithfully, including the Fortran IDAMAX column offset
/// used in the overflow test.
/// Reference: Req: SSS-TD03AY, plans/20261218_173616_complete-slicot-port.md
pub fn td03ay(index: &[usize], dcoeff: MatRef<'_, f64>, ucoeff: &[Mat<f64>]) -> Result<Td03ayOut> {
    let pwork = index.len();
    let n: usize = index.iter().sum();
    let kmax = index.iter().copied().max().unwrap_or(0) + 1;
    if dcoeff.nrows() != pwork || dcoeff.ncols() < kmax {
        return Err(Error::IllegalArgument("DCOEFF"));
    }
    if ucoeff.len() < kmax || ucoeff.is_empty() {
        return Err(Error::IllegalArgument("UCOEFF"));
    }
    let mwork = ucoeff[0].ncols();
    if ucoeff.iter().any(|u| u.nrows() != pwork || u.ncols() != mwork) {
        return Err(Error::IllegalArgument("UCOEFF"));
    }
    let mut a = Mat::<f64>::zeros(n, n);
    for j in 1..n {
        a[(j, j - 1)] = 1.0;
    }
    let mut b = Mat::<f64>::zeros(n, mwork);
    let mut c = Mat::<f64>::zeros(pwork, n);
    let mut d = Mat::<f64>::zeros(pwork, mwork);
    let smlnum = f64::MIN_POSITIVE / f64::EPSILON;
    let bignum = 1.0 / smlnum;
    let u0 = &ucoeff[0];
    let mut ibias = 2usize;
    let mut ja = 0usize;
    for i in 0..pwork {
        let info = Error::Computation { info: i as i32 + 1, reason: "leading coefficient of D(s) nearly zero" };
        let absdia = dcoeff[(i, 0)].abs();
        let umax1 = (0..mwork).map(|j| u0[(i, j)].abs()).fold(0.0, f64::max);
        if absdia < smlnum || (absdia < 1.0 && umax1 > absdia * bignum) {
            return Err(info);
        }
        let diag = 1.0 / dcoeff[(i, 0)];
        let indcur = index[i];
        if indcur != 0 {
            ibias += indcur;
            ja += indcur;
            /* Fortran IDAMAX over DCOEFF(I,2:) yields an offset that is
            then used as a column of DCOEFF(I,:); kept as written. */
            let mut off = 0;
            for k in 1..indcur {
                if dcoeff[(i, 1 + k)].abs() > dcoeff[(i, 1 + off)].abs() {
                    off = k;
                }
            }
            let absdmx = dcoeff[(i, off)].abs();
            if umax1 > 1.0 {
                let over = if absdia >= 1.0 {
                    absdmx / absdia > bignum / umax1
                } else {
                    absdmx > bignum * absdia / umax1
                };
                if over {
                    return Err(info);
                }
            }
            for k in 2..=indcur + 1 {
                let ia = ibias - k - 1;
                let temp = -diag * dcoeff[(i, k - 1)];
                a[(ia, ja - 1)] = temp;
                for j in 0..mwork {
                    b[(ia, j)] = ucoeff[k - 1][(i, j)] + temp * u0[(i, j)];
                }
            }
            if ja < n {
                a[(ja, ja - 1)] = 0.0;
            }
            c[(i, ja - 1)] = diag;
        }
        for j in 0..mwork {
            d[(i, j)] = diag * u0[(i, j)];
        }
    }
    Ok(Td03ayOut { a, b, c, d })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn first_order_rows() {
        // T(s) = [ (s+3)/(s+2) ; 1/(2s+4) ]
        let dc = mat![[1.0, 2.0], [2.0, 4.0]];
        let u = vec![mat![[1.0], [0.0]], mat![[3.0], [1.0]]];
        let r = td03ay(&[1, 1], dc.as_ref(), &u).unwrap();
        assert_eq!(r.a, mat![[-2.0, 0.0], [0.0, -2.0]]);
        assert_eq!(r.b, mat![[1.0], [1.0]]);
        assert_eq!(r.c, mat![[1.0, 0.0], [0.0, 0.5]]);
        assert_eq!(r.d, mat![[1.0], [0.0]]);
        let dz = mat![[0.0, 1.0], [1.0, 1.0]];
        assert_eq!(td03ay(&[1, 1], dz.as_ref(), &u).unwrap_err(), Error::Computation { info: 1, reason: "leading coefficient of D(s) nearly zero" });
    }
}
