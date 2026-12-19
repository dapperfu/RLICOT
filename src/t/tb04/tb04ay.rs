//! TB04AY: row-wise transfer matrix of a state-space system, for TB04AD (SSS-TB04AY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::t::tb01::{tb01ud, tb01zd, JobZ};
use faer::{Col, Mat, MatMut, MatRef};

/// Result of [`tb04ay`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tb04ay {
    /// Order of the controllable part computed by TB01UD.
    pub ncont: usize,
    /// Orders of the diagonal blocks of the staircase A (Fortran NBLK/IWORK(1:N)
    /// as left by TB01UD): the `indcon` controllable blocks, then `n - ncont`
    /// when `indcon < n`. TB04AD reads it for TB01XD's lower bandwidth.
    pub nblk: Vec<usize>,
    /// Degree of the monic denominator of each row (Fortran INDEXD).
    pub indexd: Vec<usize>,
    /// `pwork x (n+1)`: row `i` holds the denominator coefficients, leading first,
    /// in columns `0..=indexd[i]` (other columns zero).
    pub dcoeff: Mat<f64>,
    /// `ucoeff[k]` (`pwork x mwork`, `k = 0..=n`) is Fortran `UCOEFF(.,.,k+1)`;
    /// row `i` is set for `k <= indexd[i]` (zero beyond).
    pub ucoeff: Vec<Mat<f64>>,
}

/// Purpose: Port of SLICOT TB04AY. Compute `T(s) = inv(D(s)) U(s)` row by row
/// for `(A, B, C, D)` with `a` `n x n`, `b` `n x mwork`, `c` `pwork x n`, `d` `pwork x mwork`.
/// Rationale: Same steps as the Fortran: TB01UD on the system, then TB01ZD on the dual of
/// each single-output row and the polynomial recursions on the scaled Hessenberg matrix.
/// Assumptions: `a`, `b`, `c` are overwritten by the TB01UD staircase form, as in the Fortran.
/// Constraints: `tol1` goes to TB01ZD, `tol2` to TB01UD (`<= 0` selects their defaults).
/// Reference: Req: SSS-TB04AY, plans/20261218_173616_complete-slicot-port.md
pub fn tb04ay(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatRef<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Tb04ay> {
    let n = a.nrows();
    let mwork = b.ncols();
    let pwork = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != pwork || d.ncols() != mwork {
        return Err(Error::IllegalArgument("D"));
    }
    let ud = tb01ud(JobZ::None, a.as_mut(), b.as_mut(), c.as_mut(), tol2)?;
    let ncont = ud.ncont;
    let mut nblk = ud.nblk;
    if nblk.len() < n {
        nblk.push(n - ncont);
    }
    let mut indexd = vec![0usize; pwork];
    let mut dcoeff = Mat::<f64>::zeros(pwork, n + 1);
    let mut ucoeff = vec![Mat::<f64>::zeros(pwork, mwork); n + 1];
    for i in 0..pwork {
        let mut at = a.as_ref().submatrix(0, 0, ncont, ncont).transpose().to_owned();
        let mut cv = Col::from_fn(ncont, |j| c[(i, j)]);
        let mut cz = b.as_ref().submatrix(0, 0, ncont, mwork).transpose().to_owned();
        let nminl = tb01zd(JobZ::None, at.as_mut(), cv.as_mut(), cz.as_mut(), tol1)?.ncont;
        indexd[i] = nminl;
        dcoeff[(i, 0)] = 1.0;
        for j in 0..mwork {
            ucoeff[0][(i, j)] = d[(i, j)];
        }
        if nminl == 1 {
            let temp = -at[(0, 0)];
            dcoeff[(i, 1)] = temp;
            for j in 0..mwork {
                ucoeff[1][(i, j)] = d[(i, j)] * temp + cv[0] * cz[(j, 0)];
            }
        } else if nminl > 1 {
            // 1-based views of AT and the scale/subdiagonal vectors, as in the Fortran.
            macro_rules! t {
                ($r:expr, $c:expr) => {
                    at[(($r) - 1, ($c) - 1)]
                };
            }
            let mut cvec = vec![cv[0]; nminl];
            for k in 1..nminl {
                cvec[k] = at[(k, k - 1)];
            }
            let nplus = nminl + 1;
            let mut s = vec![1.0f64; nminl];
            for jw in (1..=nminl).rev() {
                for j in jw..=nminl {
                    t!(jw, j) *= s[j - 1];
                }
                let f = cvec[jw - 1];
                for x in s[jw - 1..nminl].iter_mut() {
                    *x *= f;
                }
            }
            for iv in 2..=nminl {
                let jw = nplus - iv;
                let iwplus = jw + 1;
                let ivmin1 = iv - 1;
                for k in 1..=ivmin1 {
                    t!(iv, k) = -t!(iwplus, jw + k);
                }
                if iv != 2 {
                    for k in 1..=iv - 2 {
                        t!(iv, k) += t!(ivmin1, k);
                    }
                    for k in 2..=ivmin1 {
                        let mut sum = 0.0;
                        for q in 0..k - 1 {
                            sum += t!(iwplus, jw + 1 + q) * t!(iv - 1 - q, k - 1 - q);
                        }
                        t!(iv, k) -= sum;
                    }
                }
            }
            for k in 2..=nplus {
                dcoeff[(i, k - 1)] = -t!(1, k - 1);
            }
            for k in 1..nminl {
                dcoeff[(i, k)] += t!(nminl, k);
            }
            for k in 3..=nplus {
                let mut sum = 0.0;
                for q in 0..k - 2 {
                    sum += t!(1, 1 + q) * t!(nminl - q, k - 2 - q);
                }
                dcoeff[(i, k - 1)] -= sum;
            }
            for l in 0..nminl {
                for j in 0..mwork {
                    cz[(j, l)] *= s[l];
                }
            }
            for k in 2..=nplus {
                for j in 0..mwork {
                    ucoeff[k - 1][(i, j)] = cz[(j, k - 2)] + dcoeff[(i, k - 1)] * d[(i, j)];
                }
            }
            for k in 3..=nplus {
                for j in 0..mwork {
                    let mut sum = 0.0;
                    for q in 0..k - 2 {
                        sum += t!(nminl - q, k - 2 - q) * cz[(j, q)];
                    }
                    ucoeff[k - 1][(i, j)] += sum;
                }
            }
        }
    }
    Ok(Tb04ay { ncont, nblk, indexd, dcoeff, ucoeff })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn second_order_siso() {
        // x1' = x2, x2' = -2 x1 - 3 x2 + u, y = x1: G(s) = 1 / (s^2 + 3 s + 2).
        let mut a = faer::mat![[0.0, 1.0], [-2.0, -3.0]];
        let mut b = faer::mat![[0.0], [1.0]];
        let mut c = faer::mat![[1.0, 0.0]];
        let d = faer::mat![[0.0]];
        let r = tb04ay(a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), 0.0, 0.0).unwrap();
        assert_eq!(r.indexd, vec![2]);
        for (k, e) in [1.0, 3.0, 2.0].iter().enumerate() {
            assert!((r.dcoeff[(0, k)] - e).abs() < 1e-12);
        }
        for (k, e) in [0.0, 0.0, 1.0].iter().enumerate() {
            assert!((r.ucoeff[k][(0, 0)] - e).abs() < 1e-12);
        }
    }
}
