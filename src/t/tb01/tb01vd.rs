//! TB01VD: output normal form parameter vector of a stable discrete-time
//! system (SSS-TB01VD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::tb01vy::Apply;
use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dormqr::dormqr;
use crate::la::dtrsm::dtrsm;
use crate::la::level3::dgemm;
use crate::s::sb03::{sb03od, Sb03mdFact};
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// TB01VD: convert the stable discrete-time system `(A, B, C, D)` with
/// initial state `x0` to output normal form and return its parameter vector
/// `theta` (length `n*(l+m+1)+l*m`). `a` (`n x n`), `b` (`n x m`), `c`
/// (`l x n`) and `x0` are overwritten by the system that `theta` defines
/// (the one [`tb01vy`](super::tb01vy::tb01vy) rebuilds with the same `apply`).
///
/// Errors (`Computation`): 1 the Lyapunov equation has `scale = 0`,
/// 2 `A` is not discrete-time stable (also when SB03OD reports a nearly
/// singular equation), 3 the QR algorithm failed for `A`.
///
/// Purpose: Port of SLICOT TB01VD.
/// Rationale: Same steps as the Fortran: SB03OD for the Cholesky factor T,
/// `A = T A inv(T)`, the QR of the transposed observability matrix with a
/// sign-fixed Q, and the N orthogonal transformations read out into `theta`.
/// Constraints: no workspace arguments; `theta` is returned.
/// Reference: Req: SSS-TB01VD, plans/20261218_173616_complete-slicot-port.md
pub fn tb01vd(
    apply: Apply,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatRef<'_, f64>,
    x0: &mut [f64],
) -> Result<Vec<f64>> {
    let n = a.nrows();
    let m = b.ncols();
    let l = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if m > 0 && b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if n > 0 && c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != l || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if x0.len() < n {
        return Err(Error::IllegalArgument("X0"));
    }
    let mut theta = vec![0.0; n * (l + m + 1) + l * m];
    if n.max(m).max(l) == 0 {
        return Ok(theta);
    }
    if n == 0 {
        for j in 0..m {
            for i in 0..l {
                theta[j * l + i] = d[(i, j)];
            }
        }
        return Ok(theta);
    }
    if l == 0 {
        for j in 0..m {
            for i in 0..n {
                theta[j * n + i] = b[(i, j)];
            }
        }
        theta[n * m..n * m + n].copy_from_slice(&x0[..n]);
        return Ok(theta);
    }
    let piby2 = 2.0 * 1.0f64.atan();

    // Solve A'*Q*A - Q = -scale^2*C'*C for the Cholesky factor T of Q.
    let mut acopy = a.to_owned();
    let mut schur = Mat::<f64>::zeros(n, n);
    let lyap = match sb03od(Dico::Discrete, Sb03mdFact::NotFactored, Trans::No, acopy.as_mut(), schur.as_mut(), c.as_ref()) {
        Ok(r) if !r.perturbed => r,
        Err(Error::Computation { info: 6, .. }) => {
            return Err(Error::Computation { info: 3, reason: "the QR algorithm failed for A" })
        }
        Err(Error::IllegalArgument(s)) => return Err(Error::IllegalArgument(s)),
        _ => return Err(Error::Computation { info: 2, reason: "A is not discrete-time stable" }),
    };
    let scale = lyap.scale;
    if scale == 0.0 {
        return Err(Error::Computation { info: 1, reason: "the Lyapunov equation was solved with scale = 0" });
    }
    let t = lyap.u.as_ref();

    // A = T*A*inv(T); B = T*B/scale; x0 = T*x0/scale; C = scale*C*inv(T).
    let ta = triu_mul(t, a.as_ref(), 1.0);
    a.copy_from(&ta);
    dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, t, a.as_mut());
    if m > 0 {
        let tb = triu_mul(t, b.as_ref(), 1.0 / scale);
        b.copy_from(&tb);
    }
    let xm = Mat::from_fn(n, 1, |i, _| x0[i]);
    let tx = triu_mul(t, xm.as_ref(), 1.0);
    for i in 0..n {
        x0[i] = tx[(i, 0)] * (1.0 / scale);
    }
    dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, scale, t, c.as_mut());

    // Transposed observability matrix [C', A'C', ..., A'^(n-1)C'] and its QR.
    let mut ca = Mat::<f64>::zeros(n, l * n);
    for i in 0..l {
        for j in 0..n {
            ca[(j, i)] = c[(i, j)];
        }
    }
    for i in 1..n {
        let prev = ca.as_ref().subcols(l * (i - 1), l).to_owned();
        dgemm(Trans::Yes, Trans::No, 1.0, a.as_ref(), prev.as_ref(), 0.0, ca.as_mut().subcols_mut(l * i, l));
    }
    let tau = dgeqrf(ca.as_mut());

    // Q with the signs that make diag(R) nonnegative.
    let mut q = Mat::<f64>::from_fn(n, n, |i, j| if i == j { if ca[(i, i)] < 0.0 { -1.0 } else { 1.0 } } else { 0.0 });
    dormqr(Side::Left, Trans::No, ca.as_ref().subcols(0, n), &tau[..n], q.as_mut());

    // A = Q'*A*Q, B = Q'*B, C = C*Q, x0 = Q'*x0.
    let mut w = Mat::<f64>::zeros(n, n);
    dgemm(Trans::Yes, Trans::No, 1.0, q.as_ref(), a.as_ref(), 0.0, w.as_mut());
    dgemm(Trans::No, Trans::No, 1.0, w.as_ref(), q.as_ref(), 0.0, a.as_mut());
    if m > 0 {
        let bc = b.to_owned();
        dgemm(Trans::Yes, Trans::No, 1.0, q.as_ref(), bc.as_ref(), 0.0, b.as_mut());
    }
    let cc = c.to_owned();
    dgemm(Trans::No, Trans::No, 1.0, cc.as_ref(), q.as_ref(), 0.0, c.as_mut());
    let xc = Mat::from_fn(n, 1, |i, _| x0[i]);
    let mut xq = Mat::<f64>::zeros(n, 1);
    dgemm(Trans::Yes, Trans::No, 1.0, q.as_ref(), xc.as_ref(), 0.0, xq.as_mut());
    for i in 0..n {
        x0[i] = xq[(i, 0)];
    }

    // [C; A] in one (n+l)-by-n work matrix, reduced by N orthogonal steps.
    let mut wk = Mat::<f64>::from_fn(n + l, n, |i, j| if i < l { c[(i, j)] } else { a[(i - l, j)] });
    let mut jw = vec![0.0; n];
    for i in 1..=n {
        let r0 = n - i;
        let th = (i - 1) * l;
        for k in 0..l {
            theta[th + k] = wk[(r0 + 1 + k, r0)];
        }
        let ri = wk[(r0, r0)];
        let ti = crate::la::dnrm2::dnrm2(faer::col::ColRef::from_slice(&theta[th..th + l]));
        for j in 0..n {
            jw[j] = (0..l).map(|k| wk[(r0 + 1 + k, j)] * theta[th + k]).sum::<f64>();
        }
        let alpha = if ti > 0.0 { (ri - 1.0) / ti / ti } else { -0.5 };
        for j in 0..n {
            let s = alpha * jw[j];
            for k in 0..l {
                wk[(r0 + 1 + k, j)] += theta[th + k] * s;
            }
        }
        for j in 0..n {
            let s = -wk[(r0, j)];
            for k in 0..l {
                wk[(r0 + 1 + k, j)] += theta[th + k] * s;
            }
        }
        for j in 0..n {
            jw[j] += ri * wk[(r0, j)];
        }
        for j in 0..n {
            for k in r0 + 1..=r0 + l {
                wk[(k - 1, j)] = wk[(k, j)];
            }
            wk[(r0 + l, j)] = jw[j];
        }
        if apply == Apply::Bijective && ti != 0.0 {
            let f = (ti * piby2).tan() / ti;
            theta[th..th + l].iter_mut().for_each(|x| *x *= f);
        }
    }
    if m > 0 {
        for j in 0..m {
            for i in 0..n {
                theta[n * l + j * n + i] = b[(i, j)];
            }
            for i in 0..l {
                theta[n * (l + m) + j * l + i] = d[(i, j)];
            }
        }
    }
    let off = n * (l + m) + l * m;
    theta[off..off + n].copy_from_slice(&x0[..n]);
    Ok(theta)
}

/// `alpha * triu(t) * x` (DTRMM Left/Upper/NoTranspose/NonUnit).
fn triu_mul(t: MatRef<'_, f64>, x: MatRef<'_, f64>, alpha: f64) -> Mat<f64> {
    let mut y = x.to_owned();
    crate::la::level3::dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, alpha, t, y.as_mut());
    y
}

#[cfg(test)]
mod tests {
    use super::super::tb01vy::tb01vy;
    use super::*;

    #[test]
    fn roundtrip_with_tb01vy() {
        let (n, m, l) = (3, 2, 2);
        let a0 = Mat::from_fn(n, n, |i, j| if i == j { 0.5 } else { 0.1 * (i as f64 - j as f64) });
        let b0 = Mat::from_fn(n, m, |i, j| 0.3 * i as f64 - 0.2 * j as f64 + 0.1);
        let c0 = Mat::from_fn(l, n, |i, j| [[1.0, 0.0, 0.3], [0.2, -1.0, 0.5]][i][j]);
        let d0 = Mat::from_fn(l, m, |i, j| (i + 2 * j) as f64);
        for apply in [Apply::Bijective, Apply::None] {
            let (mut a, mut b, mut c) = (a0.clone(), b0.clone(), c0.clone());
            let mut x0 = vec![1.0, -1.0, 0.5];
            let theta = tb01vd(apply, a.as_mut(), b.as_mut(), c.as_mut(), d0.as_ref(), &mut x0).unwrap();
            // [C; A] has orthonormal columns in output normal form, and B, D, x0 are read back from theta.
            let ac = Mat::from_fn(n + l, n, |i, j| if i < l { c[(i, j)] } else { a[(i - l, j)] });
            let g = ac.transpose() * &ac;
            for i in 0..n {
                for j in 0..n {
                    assert!((g[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
                }
            }
            let (mut a2, mut b2, mut c2, mut d2) = (Mat::zeros(n, n), Mat::zeros(n, m), Mat::zeros(l, n), Mat::zeros(l, m));
            let mut x2 = vec![0.0; n];
            tb01vy(apply, &theta, a2.as_mut(), b2.as_mut(), c2.as_mut(), d2.as_mut(), &mut x2).unwrap();
            assert_eq!(b, b2);
            assert_eq!(d0, d2);
            assert_eq!(x0, x2);
        }
    }

    #[test]
    fn unstable_a() {
        let mut a = Mat::from_fn(1, 1, |_, _| 2.0);
        let mut b = Mat::zeros(1, 0);
        let mut c = Mat::from_fn(1, 1, |_, _| 1.0);
        let d = Mat::zeros(1, 0);
        let r = tb01vd(Apply::None, a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), &mut [0.0]);
        assert!(matches!(r, Err(Error::Computation { info: 2, .. })));
    }
}
