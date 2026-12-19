//! DTRSYL: solve the real quasi-triangular Sylvester equation
//! `A*X + isgn*X*B = scale*C` (no-transpose case of reference LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dlasy2::dlasy2;
use faer::{Mat, MatMut, MatRef};

/// Result of [`dtrsyl`]: `perturbed` is LAPACK's INFO = 1 (A and -isgn*B
/// have close or common eigenvalues and perturbed values were used).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dtrsyl {
    pub scale: f64,
    pub perturbed: bool,
}

/// Block boundaries `(k1, k2)` (0-based, inclusive) of a quasi-triangular
/// upper matrix, in increasing order.
fn blocks(t: MatRef<'_, f64>) -> Vec<(usize, usize)> {
    let n = t.nrows();
    let mut out = Vec::new();
    let mut k = 0;
    while k < n {
        if k + 1 < n && t[(k + 1, k)] != 0.0 {
            out.push((k, k + 1));
            k += 2;
        } else {
            out.push((k, k));
            k += 1;
        }
    }
    out
}

/// DTRSYL with TRANA = TRANB = 'N': `a` is `m`-by-`m` and `b` is `n`-by-`n`,
/// both upper quasi-triangular in Schur canonical form; `c` (`m`-by-`n`) is
/// overwritten by X. `isgn` is +1 or -1. The 1-by-2 and 2-by-1 block
/// systems are solved with DLASY2 instead of DLALN2 (same equation).
/// Purpose: Schur-Schur Sylvester solve used by SB04ND.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtrsyl(isgn: i32, a: MatRef<'_, f64>, b: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Dtrsyl {
    let (m, n) = (a.nrows(), b.nrows());
    let mut res = Dtrsyl { scale: 1.0, perturbed: false };
    if m == 0 || n == 0 {
        return res;
    }
    let eps = dlamch(Mach::Precision);
    let smlnum = dlamch(Mach::SafeMin) * (m * n) as f64 / eps;
    let bignum = 1.0 / smlnum;
    let smin = smlnum.max(eps * dlange(Norm::Max, a)).max(eps * dlange(Norm::Max, b));
    let sgn = isgn as f64;
    let ablk = blocks(a);
    for (l1, l2) in blocks(b) {
        for &(k1, k2) in ablk.iter().rev() {
            // VEC(k, l) = C(k, l) - (A(k, k2+1:) C(k2+1:, l) + sgn C(k, :l1) B(:l1, l))
            let vec = Mat::from_fn(k2 - k1 + 1, l2 - l1 + 1, |i, j| {
                let (k, l) = (k1 + i, l1 + j);
                let suml: f64 = (k2 + 1..m).map(|p| a[(k, p)] * c[(p, l)]).sum();
                let sumr: f64 = (0..l1).map(|p| c[(k, p)] * b[(p, l)]).sum();
                c[(k, l)] - (suml + sgn * sumr)
            });
            let (x, scaloc) = if k1 == k2 && l1 == l2 {
                let mut a11 = a[(k1, k1)] + sgn * b[(l1, l1)];
                if a11.abs() <= smin {
                    a11 = smin;
                    res.perturbed = true;
                }
                let (da11, db) = (a11.abs(), vec[(0, 0)].abs());
                let mut scaloc = 1.0;
                if da11 < 1.0 && db > 1.0 && db > bignum * da11 {
                    scaloc = 1.0 / db;
                }
                (Mat::from_fn(1, 1, |_, _| vec[(0, 0)] * scaloc / a11), scaloc)
            } else {
                let r = dlasy2(
                    false,
                    false,
                    isgn,
                    a.submatrix(k1, k1, k2 - k1 + 1, k2 - k1 + 1),
                    b.submatrix(l1, l1, l2 - l1 + 1, l2 - l1 + 1),
                    vec.as_ref(),
                );
                res.perturbed |= r.perturbed;
                (r.x, r.scale)
            };
            if scaloc != 1.0 {
                for j in 0..n {
                    for i in 0..m {
                        c[(i, j)] *= scaloc;
                    }
                }
                res.scale *= scaloc;
            }
            for i in 0..x.nrows() {
                for j in 0..x.ncols() {
                    c[(k1 + i, l1 + j)] = x[(i, j)];
                }
            }
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn solves_with_2x2_blocks() {
        let a = mat![[1.0, 2.0, 3.0], [-2.0, 1.0, 1.0], [0.0, 0.0, 4.0]];
        let b = mat![[2.0, 1.0, 0.5, 1.0], [0.0, -3.0, 1.0, 2.0], [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, -1.0, 1.0]];
        let x = Mat::from_fn(3, 4, |i, j| (i as f64) - 0.5 * j as f64 + 1.0);
        for isgn in [1, -1] {
            let c0 = &a * &x + (isgn as f64) * (&x * &b);
            let mut c = c0.clone();
            let r = dtrsyl(isgn, a.as_ref(), b.as_ref(), c.as_mut());
            assert_eq!(r.scale, 1.0);
            assert!(!r.perturbed);
            for i in 0..3 {
                for j in 0..4 {
                    assert!((c[(i, j)] - x[(i, j)]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn singular_is_perturbed() {
        let a = mat![[1.0]];
        let b = mat![[-1.0]];
        let mut c = mat![[1.0]];
        assert!(dtrsyl(1, a.as_ref(), b.as_ref(), c.as_mut()).perturbed);
    }
}
