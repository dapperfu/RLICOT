//! SB01MD: state feedback pole assignment for a single-input system in
//! orthogonal canonical form (SSS-SB01MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlartg::dlartg;
use crate::la::drot::drot;
use faer::{ColMut, MatMut};

/// Rotate rows `k`, `k+1` (0-based) of `a` over columns `c0..`.
fn rot_rows(a: MatMut<'_, f64>, k: usize, c0: usize, c: f64, s: f64) {
    let nc = a.ncols();
    let (mut r0, mut r1) = a.subrows_mut(k, 2).split_at_row_mut(1);
    drot(
        r0.as_mut().subcols_mut(c0, nc - c0).row_mut(0).transpose_mut(),
        r1.as_mut().subcols_mut(c0, nc - c0).row_mut(0).transpose_mut(),
        c,
        s,
    );
}

/// Rotate columns `k`, `k+1` (0-based) of `a` over rows `0..nr`.
fn rot_cols(a: MatMut<'_, f64>, k: usize, nr: usize, c: f64, s: f64) {
    let (mut c0, mut c1) = a.subcols_mut(k, 2).split_at_col_mut(1);
    drot(c0.as_mut().subrows_mut(0, nr).col_mut(0), c1.as_mut().subrows_mut(0, nr).col_mut(0), c, s);
}

/// SB01MD: compute the feedback row `g` (length `ncont`) of the
/// single-input system `(a, b)`, `a` being `ncont x ncont` and `b` of length
/// `ncont` in the canonical form of AB01MD, so that `a - b*g` has the poles
/// `wr + i*wi` (complex conjugate pairs consecutive).
///
/// On exit `a` holds the upper quasi-triangular `S = Z'*(A - B*G)*Z`, `b`
/// holds `Z'*B`, and the leading `ncont x ncont` part of the `n x n` matrix
/// `z` (on entry the AB01MD transformation) holds `Z`; `g` refers to the
/// original system. If `ncont == 0`, `n == 0` or `b[0] == 0` (system not
/// completely controllable) nothing is changed and `g` is zero.
pub fn sb01md(
    mut a: MatMut<'_, f64>,
    mut b: ColMut<'_, f64>,
    wr: &[f64],
    wi: &[f64],
    mut z: MatMut<'_, f64>,
) -> Result<Vec<f64>> {
    let nc = a.nrows();
    let n = z.nrows();
    if n < nc {
        return Err(Error::IllegalArgument("N"));
    }
    if a.ncols() != nc || b.nrows() != nc || wr.len() < nc || wi.len() < nc || z.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let mut g = vec![0.0; nc];
    if nc == 0 || n == 0 || b[0] == 0.0 {
        return Ok(g);
    }
    if nc == 1 {
        let p = a[(0, 0)] - wr[0];
        a[(0, 0)] = wr[0];
        g[0] = p / b[0];
        z[(0, 0)] = 1.0;
        return Ok(g);
    }
    // 1-based work vector of length 3*nc, as DWORK in the Fortran.
    let mut w = vec![0.0; 3 * nc + 1];
    let n2 = 2 * nc;
    w[n2 + 1..=n2 + nc].copy_from_slice(&wi[..nc]);
    let b1 = b[0];
    b[0] = 1.0;
    let mut l = 0usize;
    let mut ll = 0usize;
    // Row i (1-based) of a, columns i..nc, dotted with w[off+i..].
    let dot = |a: &MatMut<'_, f64>, w: &[f64], i: usize, off: usize| -> f64 {
        (i..=nc).map(|k| a[(i - 1, k - 1)] * w[off + k]).sum()
    };
    loop {
        l += 1;
        ll += 1;
        let compl = w[n2 + l] != 0.0;
        // At l == nc the Fortran LP1 keeps its previous value, nc.
        let lp1 = (l + 1).min(nc);
        if l != nc {
            if ll != 2 {
                w[nc] = 1.0;
                let p = wr[l - 1];
                if compl {
                    // Complex eigenvector.
                    w[n2] = 1.0;
                    let t = w[n2 + l];
                    let q = t * w[n2 + lp1];
                    w[n2 + l] = 1.0;
                    w[n2 + lp1] = q;
                    for i in (lp1..=nc).rev() {
                        let d1 = dot(&a, &w, i, 0);
                        let d2 = dot(&a, &w, i, nc);
                        let sub = a[(i - 1, i - 2)];
                        w[i - 1] = (p * w[i] + q * w[nc + i] - d1) / sub;
                        w[nc + i - 1] = (p * w[nc + i] + w[i] - d2) / sub;
                    }
                } else {
                    // Real eigenvector.
                    for i in (lp1..=nc).rev() {
                        let d1 = dot(&a, &w, i, 0);
                        w[i - 1] = (p * w[i] - d1) / a[(i - 1, i - 2)];
                    }
                }
            }
            // Transform the eigenvector.
            for k in (l..nc).rev() {
                let (r, s) = if ll != 2 { (w[k], w[k + 1]) } else { (w[nc + k], w[nc + k + 1]) };
                let (p, q, t) = dlartg(r, s);
                w[k] = t;
                let nj = if ll != 2 {
                    (k - 1).max(l)
                } else {
                    w[nc + k] = t;
                    l - 1
                };
                rot_rows(a.as_mut(), k - 1, nj - 1, p, q);
                let ni = if compl && ll == 1 { nc } else { (k + 2).min(nc) };
                rot_cols(a.as_mut(), k - 1, ni, p, q);
                if k == l {
                    let t = b[k - 1];
                    b[k - 1] = p * t;
                    b[k] = -q * t;
                }
                rot_cols(z.as_mut(), k - 1, nc, p, q);
                if compl && ll != 2 {
                    let t = w[nc + k];
                    w[nc + k] = p * t + q * w[nc + k + 1];
                    w[nc + k + 1] = p * w[nc + k + 1] - q * t;
                }
            }
        }
        if compl && ll == 1 {
            continue;
        }
        // Pivot row for the element(s) of G.
        let (k, r) = if l != nc && b[lp1 - 1].abs() > b[l - 1].abs() { (lp1, b[lp1 - 1]) } else { (l, b[l - 1]) };
        if !compl {
            let mut p = a[(k - 1, l - 1)];
            if k == l {
                p -= wr[l - 1];
            }
            p /= r;
            for i in 0..lp1 {
                a[(i, l - 1)] -= p * b[i];
            }
            g[l - 1] = p / b1;
        } else {
            let mut p = a[(k - 1, l - 2)];
            let mut q = a[(k - 1, l - 1)];
            if k == l {
                p -= (w[nc + l] / w[l - 1]) * w[n2 + l];
                q = q - wr[l - 1] + (w[nc + l - 1] / w[l - 1]) * w[n2 + l];
            }
            p /= r;
            q /= r;
            for i in 0..lp1 {
                a[(i, l - 2)] -= p * b[i];
                a[(i, l - 1)] -= q * b[i];
            }
            g[l - 2] = p / b1;
            g[l - 1] = q / b1;
        }
        if l == nc {
            break;
        }
        ll = 0;
    }
    // Transform G back: G <- Z(1:nc,1:nc) * G.
    let gz: Vec<f64> = (0..nc).map(|i| (0..nc).map(|j| z[(i, j)] * g[j]).sum()).collect();
    for i in 0..nc {
        b[i] *= b1;
    }
    for j in 0..nc {
        for i in (j + 2)..nc {
            a[(i, j)] = 0.0;
        }
    }
    Ok(gz)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Mat, col, mat};

    fn closed(a0: &Mat<f64>, b0: &[f64], g: &[f64]) -> Mat<f64> {
        Mat::from_fn(a0.nrows(), a0.ncols(), |i, j| a0[(i, j)] - b0[i] * g[j])
    }

    #[test]
    fn hessenberg_real_poles() {
        let a0 = mat![[1.0, 2.0, 0.5], [3.0, -1.0, 2.0], [0.0, 1.5, 4.0]];
        let b0 = [2.0, 0.0, 0.0];
        let mut a = a0.clone();
        let mut b = col![2.0, 0.0, 0.0];
        let mut z = Mat::<f64>::identity(3, 3);
        let g = sb01md(a.as_mut(), b.as_mut(), &[-1.0, -2.0, -3.0], &[0.0; 3], z.as_mut()).unwrap();
        let c = closed(&a0, &b0, &g);
        let s = z.transpose() * &c * &z;
        for i in 0..3 {
            for j in 0..3 {
                assert!((s[(i, j)] - a[(i, j)]).abs() < 1e-10, "S({i},{j})");
            }
        }
        let mut d: Vec<f64> = (0..3).map(|i| a[(i, i)]).collect();
        d.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((d[0] + 3.0).abs() < 1e-10 && (d[1] + 2.0).abs() < 1e-10 && (d[2] + 1.0).abs() < 1e-10);
        assert!(a[(1, 0)].abs() < 1e-10 && a[(2, 1)].abs() < 1e-10);
    }

    #[test]
    fn complex_pair() {
        let a0 = mat![[0.0, 1.0], [1.0, 0.0]];
        let mut a = a0.clone();
        let mut b = col![1.0, 0.0];
        let mut z = Mat::<f64>::identity(2, 2);
        let g = sb01md(a.as_mut(), b.as_mut(), &[-1.0, -1.0], &[2.0, -2.0], z.as_mut()).unwrap();
        // Characteristic polynomial s^2 + 2s + 5.
        let c = closed(&a0, &[1.0, 0.0], &g);
        let tr = c[(0, 0)] + c[(1, 1)];
        let det = c[(0, 0)] * c[(1, 1)] - c[(0, 1)] * c[(1, 0)];
        assert!((tr + 2.0).abs() < 1e-12 && (det - 5.0).abs() < 1e-12);
    }

    #[test]
    fn quick_returns_and_errors() {
        let mut a = mat![[3.0]];
        let mut b = col![2.0];
        let mut z = Mat::<f64>::zeros(1, 1);
        let g = sb01md(a.as_mut(), b.as_mut(), &[1.0], &[0.0], z.as_mut()).unwrap();
        assert_eq!((g[0], a[(0, 0)], z[(0, 0)]), (1.0, 1.0, 1.0));
        let mut b0 = col![0.0];
        assert_eq!(sb01md(a.as_mut(), b0.as_mut(), &[1.0], &[0.0], z.as_mut()).unwrap(), vec![0.0]);
        let mut a2 = Mat::<f64>::zeros(2, 2);
        let mut b2 = col![1.0, 0.0];
        assert!(matches!(
            sb01md(a2.as_mut(), b2.as_mut(), &[0.0; 2], &[0.0; 2], z.as_mut()),
            Err(Error::IllegalArgument(_))
        ));
    }
}
