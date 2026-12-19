//! ZGETRS: solve with the complex LU factors from ZGETRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{c64, MatMut, MatRef};

/// How the factored matrix is applied in [`zgetrs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZTrans {
    /// 'N': solve `A X = B`.
    No,
    /// 'C': solve `A^H X = B`.
    Conj,
}

/// ZGETRS: overwrite `b` with the solution of `A X = B` or `A^H X = B`,
/// where `lu`, `ipiv` come from `zgetrf`.
/// Purpose: Complex solve used by TC05AD and ZGECON.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn zgetrs(trans: ZTrans, lu: MatRef<'_, c64>, ipiv: &[usize], mut b: MatMut<'_, c64>) {
    let n = lu.nrows();
    for c in 0..b.ncols() {
        let mut x: Vec<c64> = (0..n).map(|i| b[(i, c)]).collect();
        zsolve(trans, lu, ipiv, &mut x);
        for i in 0..n {
            b[(i, c)] = x[i];
        }
    }
}

/// Single right-hand side form of [`zgetrs`], shared with ZGECON.
pub fn zsolve(trans: ZTrans, lu: MatRef<'_, c64>, ipiv: &[usize], x: &mut [c64]) {
    let n = lu.nrows();
    match trans {
        ZTrans::No => {
            for (k, &p) in ipiv.iter().enumerate() {
                x.swap(k, p);
            }
            for j in 0..n {
                for i in j + 1..n {
                    let t = x[j] * lu[(i, j)];
                    x[i] -= t;
                }
            }
            for j in (0..n).rev() {
                x[j] = x[j] / lu[(j, j)];
                for i in 0..j {
                    let t = x[j] * lu[(i, j)];
                    x[i] -= t;
                }
            }
        }
        ZTrans::Conj => {
            for j in 0..n {
                let mut s = x[j];
                for i in 0..j {
                    s -= lu[(i, j)].conj() * x[i];
                }
                x[j] = s / lu[(j, j)].conj();
            }
            for j in (0..n).rev() {
                let mut s = x[j];
                for i in j + 1..n {
                    s -= lu[(i, j)].conj() * x[i];
                }
                x[j] = s;
            }
            for (k, &p) in ipiv.iter().enumerate().rev() {
                x.swap(k, p);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::zgetrf::zgetrf;
    use faer::Mat;

    #[test]
    fn solves_both_forms() {
        let z = |r: f64, i: f64| c64::new(r, i);
        let a = Mat::from_fn(3, 3, |i, j| z(((i + 2 * j) % 5) as f64 + 1.0, i as f64 - j as f64 + 0.5));
        let mut lu = a.clone();
        let (ipiv, _) = zgetrf(lu.as_mut());
        let x = Mat::from_fn(3, 1, |i, _| z(i as f64, 1.0));
        let mut b = &a * &x;
        zgetrs(ZTrans::No, lu.as_ref(), &ipiv, b.as_mut());
        let mut bh = a.adjoint() * &x;
        zgetrs(ZTrans::Conj, lu.as_ref(), &ipiv, bh.as_mut());
        for i in 0..3 {
            assert!((b[(i, 0)] - x[(i, 0)]).norm() < 1e-13);
            assert!((bh[(i, 0)] - x[(i, 0)]).norm() < 1e-13);
        }
    }
}
