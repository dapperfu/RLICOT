//! DTRTRI: inverse of a triangular matrix, in place (unblocked DTRTI2 form).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::types::{Diag, Uplo};
use faer::MatMut;

/// DTRTRI: overwrite the `uplo` triangle of the square `a` with its inverse.
/// With `Diag::NonUnit`, a zero diagonal entry `a(i,i)` gives
/// `Error::Computation { info: i+1 }` and `a` is left unchanged.
///
/// Purpose: needed by SB01FY.
/// Assumptions: LAPACK uses the unblocked DTRTI2 for n < 64; this port always
/// does, so results for larger n may differ from LAPACK within rounding.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtrtri(uplo: Uplo, diag: Diag, mut a: MatMut<'_, f64>) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if diag == Diag::NonUnit {
        if let Some(i) = (0..n).find(|&i| a[(i, i)] == 0.0) {
            return Err(Error::Computation { info: i as i32 + 1, reason: "A is exactly singular" });
        }
    }
    let unit = diag == Diag::Unit;
    if uplo == Uplo::Upper {
        for j in 0..n {
            let ajj = if unit {
                -1.0
            } else {
                a[(j, j)] = 1.0 / a[(j, j)];
                -a[(j, j)]
            };
            // DTRMV upper, no transpose, on x = a(0..j, j).
            for k in 0..j {
                let t = a[(k, j)];
                if t != 0.0 {
                    for i in 0..k {
                        a[(i, j)] += t * a[(i, k)];
                    }
                    if !unit {
                        a[(k, j)] = t * a[(k, k)];
                    }
                }
            }
            for i in 0..j {
                a[(i, j)] *= ajj;
            }
        }
    } else {
        for j in (0..n).rev() {
            let ajj = if unit {
                -1.0
            } else {
                a[(j, j)] = 1.0 / a[(j, j)];
                -a[(j, j)]
            };
            // DTRMV lower, no transpose, on x = a(j+1..n, j).
            for k in (j + 1..n).rev() {
                let t = a[(k, j)];
                if t != 0.0 {
                    for i in (k + 1..n).rev() {
                        a[(i, j)] += t * a[(i, k)];
                    }
                    if !unit {
                        a[(k, j)] = t * a[(k, k)];
                    }
                }
            }
            for i in j + 1..n {
                a[(i, j)] *= ajj;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn inverts_upper_and_lower() {
        let u = mat![[2.0, 1.0, -1.0], [0.0, 4.0, 2.0], [0.0, 0.0, 0.5]];
        let mut ui = u.clone();
        dtrtri(Uplo::Upper, Diag::NonUnit, ui.as_mut()).unwrap();
        let p = &u * &ui;
        for i in 0..3 {
            for j in 0..3 {
                assert!((p[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
        let l = u.transpose().to_owned();
        let mut li = l.clone();
        dtrtri(Uplo::Lower, Diag::NonUnit, li.as_mut()).unwrap();
        let p = &l * &li;
        for i in 0..3 {
            for j in 0..3 {
                assert!((p[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
        let mut s = mat![[1.0, 2.0], [0.0, 0.0]];
        assert!(matches!(dtrtri(Uplo::Upper, Diag::NonUnit, s.as_mut()), Err(Error::Computation { info: 2, .. })));
    }
}
