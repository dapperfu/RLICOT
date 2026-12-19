//! SB03MY: continuous-time Lyapunov equation `op(A)'*X + X*op(A) = scale*C`
//! with `A` in real Schur form and `C` symmetric (SSS-SB03MY).
//! Reference: Req: SSS-SB03MY, plans/20261218_173616_complete-slicot-port.md

use super::sb03mw::sb03mw;
use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::dlasy2::dlasy2;
use crate::types::{Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// SB03MY: solve `op(A)'*X + X*op(A) = scale*C` for symmetric `X`, where
/// `A` (N-by-N) is upper quasi-triangular in Schur canonical form and `C`
/// is symmetric. `trana = Trans::No` gives `A'*X + X*A`, `Trans::Yes`
/// gives `A*X + X*A'`. `X` overwrites `C` (full matrix). Elements of `A`
/// below the first subdiagonal are not referenced.
///
/// Returns `(scale, perturbed)`; `perturbed` is Fortran INFO = 1 (`A` and
/// `-A` have common or close eigenvalues, perturbed values were used).
///
/// Purpose: Schur-form kernel of the continuous-time Lyapunov solver SB03MD.
/// Rationale: Block back substitution ported faithfully. The 2-by-1 and
/// 1-by-2 blocks use DLASY2, which solves the same small Sylvester system
/// as the Fortran DLALN2 call with complete pivoting.
/// Reference: Req: SSS-SB03MY, plans/20261218_173616_complete-slicot-port.md
pub fn sb03my(trana: Trans, a: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<(f64, bool)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if c.nrows() != n || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let mut scale = 1.0;
    let mut perturbed = false;
    if n == 0 {
        return Ok((scale, perturbed));
    }
    let notrna = trana == Trans::No;
    let eps = PRECISION;
    let smlnum = SAFE_MIN * (n * n) as f64 / eps;
    let bignum = 1.0 / smlnum;
    let mut anorm = 0.0f64;
    for j in 0..n {
        for i in 0..n.min(j + 2) {
            anorm = anorm.max(a[(i, j)].abs());
        }
    }
    let smin = smlnum.max(eps * anorm);

    // Diagonal blocks as (first, last) index pairs, in processing order.
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < n {
        if i + 1 < n && a[(i + 1, i)] != 0.0 {
            blocks.push((i, i + 1));
            i += 2;
        } else {
            blocks.push((i, i));
            i += 1;
        }
    }
    let nb = blocks.len();
    for lb in 0..nb {
        let (l1, l2) = if notrna { blocks[lb] } else { blocks[nb - 1 - lb] };
        // NOTRNA: K runs from L down the column; otherwise from L upwards.
        let ks: Vec<(usize, usize)> = if notrna {
            blocks[lb..].to_vec()
        } else {
            blocks[..nb - lb].iter().rev().copied().collect()
        };
        for (k1, k2) in ks {
            let dk = k2 - k1 + 1;
            let dl = l2 - l1 + 1;
            let mut vec = Mat::<f64>::zeros(dk, dl);
            for ii in 0..dk {
                for jj in 0..dl {
                    let (k, l) = (k1 + ii, l1 + jj);
                    let mut r = 0.0;
                    if notrna {
                        for p in 0..k1 {
                            r += a[(p, k)] * c[(p, l)];
                        }
                        let mut r2 = 0.0;
                        for p in 0..l1 {
                            r2 += c[(k, p)] * a[(p, l)];
                        }
                        r += r2;
                    } else {
                        for p in k2 + 1..n {
                            r += a[(k, p)] * c[(p, l)];
                        }
                        let mut r2 = 0.0;
                        for p in l2 + 1..n {
                            r2 += c[(k, p)] * a[(l, p)];
                        }
                        r += r2;
                    }
                    vec[(ii, jj)] = c[(k, l)] - r;
                }
            }
            let (x, scaloc) = if dk == 1 && dl == 1 {
                let mut scaloc = 1.0;
                let mut a11 = a[(k1, k1)] + a[(l1, l1)];
                let mut da11 = a11.abs();
                if da11 <= smin {
                    a11 = smin;
                    da11 = smin;
                    perturbed = true;
                }
                let db = vec[(0, 0)].abs();
                if da11 < 1.0 && db > 1.0 && db > bignum * da11 {
                    scaloc = 1.0 / db;
                }
                (Mat::from_fn(1, 1, |_, _| (vec[(0, 0)] * scaloc) / a11), scaloc)
            } else if dk == 2 && dl == 2 && k1 == l1 {
                let tr = if notrna { Trans::No } else { Trans::Yes };
                let s = sb03mw(tr, Uplo::Upper, a.submatrix(k1, k1, 2, 2), vec.as_ref())?;
                perturbed |= s.perturbed;
                (s.x, s.scale)
            } else {
                let s = dlasy2(
                    notrna,
                    !notrna,
                    1,
                    a.submatrix(k1, k1, dk, dk),
                    a.submatrix(l1, l1, dl, dl),
                    vec.as_ref(),
                );
                perturbed |= s.perturbed;
                (s.x, s.scale)
            };
            if scaloc != 1.0 {
                for j in 0..n {
                    for i in 0..n {
                        c[(i, j)] *= scaloc;
                    }
                }
                scale *= scaloc;
            }
            for ii in 0..dk {
                for jj in 0..dl {
                    c[(k1 + ii, l1 + jj)] = x[(ii, jj)];
                    if k1 != l1 {
                        c[(l1 + jj, k1 + ii)] = x[(ii, jj)];
                    }
                }
            }
        }
    }
    Ok((scale, perturbed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn check(a: &Mat<f64>, c0: &Mat<f64>) {
        for tr in [Trans::No, Trans::Yes] {
            let mut c = c0.clone();
            let (scale, pert) = sb03my(tr, a.as_ref(), c.as_mut()).unwrap();
            assert!(!pert && scale == 1.0);
            let op = if tr == Trans::Yes { a.transpose().to_owned() } else { a.clone() };
            let r: Mat<f64> = op.transpose() * &c + &c * &op - c0 * scale;
            assert!(r.norm_max() < 1e-12, "{tr:?} {}", r.norm_max());
            assert!((&c - c.transpose()).norm_max() < 1e-13);
        }
    }

    #[test]
    fn residual_mixed_blocks() {
        // Blocks: 1x1, 2x2 (complex pair), 1x1, 2x2.
        let a = mat![
            [-1.0, 0.3, -0.2, 0.5, 0.1, 0.4],
            [0.0, -2.0, 1.5, 0.2, -0.3, 0.7],
            [0.0, -0.8, -2.0, 0.6, 0.2, -0.1],
            [0.0, 0.0, 0.0, -0.5, 0.9, 0.3],
            [0.0, 0.0, 0.0, 0.0, -3.0, 2.0],
            [0.0, 0.0, 0.0, 0.0, -0.5, -3.0],
        ];
        let b = Mat::from_fn(6, 6, |i, j| ((i * 7 + j * 3) % 5) as f64 - 2.0);
        let c0: Mat<f64> = &b + b.transpose();
        check(&a, &c0);
        let a1 = mat![[-2.0, 1.0], [-1.0, -2.0]];
        check(&a1, &mat![[1.0, 2.0], [2.0, 3.0]]);
    }

    #[test]
    fn singular_and_args() {
        let a = mat![[0.0, 1.0], [0.0, 2.0]];
        let mut c = mat![[1.0, 0.0], [0.0, 1.0]];
        assert!(sb03my(Trans::No, a.as_ref(), c.as_mut()).unwrap().1);
        let mut c = Mat::<f64>::zeros(0, 0);
        assert_eq!(sb03my(Trans::No, Mat::<f64>::zeros(0, 0).as_ref(), c.as_mut()).unwrap(), (1.0, false));
        let mut c = Mat::<f64>::zeros(3, 3);
        assert!(sb03my(Trans::No, a.as_ref(), c.as_mut()).is_err());
    }
}
