//! DGERFS: iterative refinement and error bounds for an LU-solved system.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{EPS, SAFE_MIN};
use crate::la::dgetrs::dgetrs;
use crate::la::dlacn2::dlacn2;
use crate::types::Trans;
use faer::{Mat, MatMut, MatRef};

/// Purpose: DGERFS: refine each column of `x` for `op(a) X = b` with the LU
/// factors `af`, `ipiv` of DGETRF, and return (FERR, BERR) per column.
/// Rationale: LAPACK algorithm: at most 5 refinement steps while the
/// componentwise backward error halves; FERR from DLACN2 on
/// diag(|r| + nz eps (|op(A)||x| + |b|)) inv(op(A)).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgerfs(
    trans: Trans,
    a: MatRef<'_, f64>,
    af: MatRef<'_, f64>,
    ipiv: &[usize],
    b: MatRef<'_, f64>,
    mut x: MatMut<'_, f64>,
) -> (Vec<f64>, Vec<f64>) {
    const ITMAX: usize = 5;
    let n = a.nrows();
    let nrhs = b.ncols();
    let mut ferr = vec![0.0; nrhs];
    let mut berr = vec![0.0; nrhs];
    if n == 0 || nrhs == 0 {
        return (ferr, berr);
    }
    let opa = |i: usize, k: usize| if trans == Trans::No { a[(i, k)] } else { a[(k, i)] };
    let transt = if trans == Trans::No { Trans::Yes } else { Trans::No };
    let nz = (n + 1) as f64;
    let eps = EPS;
    let safe1 = nz * SAFE_MIN;
    let safe2 = safe1 / eps;
    let solve = |t: Trans, v: &mut [f64]| {
        let mut m = Mat::from_fn(n, 1, |i, _| v[i]);
        dgetrs(t, af, ipiv, m.as_mut());
        for i in 0..n {
            v[i] = m[(i, 0)];
        }
    };
    for j in 0..nrhs {
        let mut count = 1;
        let mut lstres = 3.0;
        let mut r = vec![0.0; n];
        let mut w = vec![0.0; n];
        loop {
            for i in 0..n {
                let mut s = b[(i, j)];
                let mut t = b[(i, j)].abs();
                for k in 0..n {
                    s -= opa(i, k) * x[(k, j)];
                    t += opa(i, k).abs() * x[(k, j)].abs();
                }
                r[i] = s;
                w[i] = t;
            }
            let mut s: f64 = 0.0;
            for i in 0..n {
                let q = if w[i] > safe2 { r[i].abs() / w[i] } else { (r[i].abs() + safe1) / (w[i] + safe1) };
                s = s.max(q);
            }
            berr[j] = s;
            if berr[j] > eps && 2.0 * berr[j] <= lstres && count <= ITMAX {
                solve(trans, &mut r);
                for i in 0..n {
                    x[(i, j)] += r[i];
                }
                lstres = berr[j];
                count += 1;
            } else {
                break;
            }
        }
        for i in 0..n {
            w[i] = if w[i] > safe2 { r[i].abs() + nz * eps * w[i] } else { r[i].abs() + nz * eps * w[i] + safe1 };
        }
        let est = dlacn2(n, |v, t| {
            if !t {
                // KASE = 1: diag(W) * inv(op(A))'.
                solve(transt, v);
                for i in 0..n {
                    v[i] *= w[i];
                }
            } else {
                for i in 0..n {
                    v[i] *= w[i];
                }
                solve(trans, v);
            }
        });
        let xmax = (0..n).map(|i| x[(i, j)].abs()).fold(0.0, f64::max);
        ferr[j] = if xmax != 0.0 { est / xmax } else { est };
    }
    (ferr, berr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::mat;

    #[test]
    fn refines_and_bounds() {
        let a = mat![[4.0, 1.0, 0.5], [2.0, 3.0, -1.0], [1.0, -1.0, 5.0]];
        let xt = mat![[1.0], [2.0], [-1.0]];
        let b: Mat<f64> = &a * &xt;
        let mut af = a.clone();
        let (ipiv, _) = dgetrf(af.as_mut());
        let mut x = mat![[1.01], [1.99], [-1.0]];
        let (ferr, berr) = dgerfs(Trans::No, a.as_ref(), af.as_ref(), &ipiv, b.as_ref(), x.as_mut());
        assert!((&x - &xt).norm_max() < 1e-14);
        assert!(berr[0] < 1e-15 && ferr[0] < 1e-13 && ferr[0] > 0.0);
    }
}
